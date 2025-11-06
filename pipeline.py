# model-server/pipeline.py
import cv2, math, time, gc
import numpy as np
from collections import defaultdict, deque
from pathlib import Path
import torch, torch.nn as nn, torch.nn.functional as F
from torchvision import transforms
from PIL import Image
from scipy.optimize import linear_sum_assignment
import mediapipe as mp
from ultralytics import YOLO

# ---------------- Config ----------------
class CFG:
    cam_index = 0
    width, height, fps = 640, 480, 30

    face_weights = "models/yolo12n_50epoch_widerface.pt"
    device = "cpu"
    imgsz = 640
    conf = 0.35

    ema_alpha = 0.2

    emo_backbone_weights = "models/FER_static_ResNet50_AffectNet.pt"
    emo_lstm_weights     = "models/FER_dinamic_LSTM_Aff-Wild2.pt"
    emo_seq_len = 10
    emo_every  = 2
    emo_labels = ['Neutral','Happiness','Sadness','Surprise','Fear','Disgust','Anger']

# ---------------- Face metrics ----------------
mp_mesh = mp.solutions.face_mesh.FaceMesh(
    static_image_mode=False, max_num_faces=20,
    refine_landmarks=True, min_detection_confidence=0.5, min_tracking_confidence=0.5
)

def _dist(p1, p2): return np.linalg.norm(np.array(p1)-np.array(p2))

L_EYE = dict(h=(33,133), v1=(159,145), v2=(158,153))
R_EYE = dict(h=(362,263), v1=(386,374), v2=(385,380))
MOUTH = dict(h=(61,291), v1=(13,14), v2=(81,311))

MODEL_3D = np.array([[0.,0.,0.],[-30.,-30.,-30.],[30.,-30.,-30.],
                     [-40.,30.,-30.],[40.,30.,-30.],[0.,60.,-10.]],
                    dtype=np.float32)
MODEL_IDXS = [1, 33, 263, 61, 291, 199]
IRIS_L = [468,469,470,471]; IRIS_R = [473,474,475,476]

def eye_EAR(land):
    def ear(idx):
        h = _dist(land[idx['h'][0]], land[idx['h'][1]])
        v = _dist(land[idx['v1'][0]], land[idx['v1'][1]]) + _dist(land[idx['v2'][0]], land[idx['v2'][1]])
        return v/(2.0*h+1e-6)
    return (ear(L_EYE)+ear(R_EYE))/2.0

def mouth_MAR(land):
    h = _dist(land[MOUTH['h'][0]], land[MOUTH['h'][1]])
    v = _dist(land[MOUTH['v1'][0]], land[MOUTH['v1'][1]]) + _dist(land[MOUTH['v2'][0]], land[MOUTH['v2'][1]])
    return v/(2.0*h+1e-6)

def head_pose(land, w, h):
    pts_2d = np.array([land[i] for i in MODEL_IDXS], dtype=np.float32)
    pts_2d[:,0] *= w; pts_2d[:,1] *= h
    focal = w
    cam = np.array([[focal,0,w/2],[0,focal,h/2],[0,0,1]], dtype=np.float32)
    ok, rvec, _ = cv2.solvePnP(MODEL_3D, pts_2d, cam, np.zeros((4,1)), flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok: return 0.,0.,0.
    R, _ = cv2.Rodrigues(rvec)
    sy = math.sqrt(R[0,0]**2+R[1,0]**2)
    yaw = math.degrees(math.atan2(R[2,0], sy))
    pitch = math.degrees(math.atan2(-R[2,1], R[2,2]))
    roll = math.degrees(math.atan2(-R[1,0], R[0,0]))
    return yaw, pitch, roll

def gaze_center_deviation(land):
    cL = np.mean([land[i] for i in IRIS_L], axis=0)
    cR = np.mean([land[i] for i in IRIS_R], axis=0)
    eye_center = (np.array(cL)+np.array(cR))/2.0
    return float(np.linalg.norm(eye_center - np.array([0.5,0.5])))

def match_landmarks_to_boxes(landmarks_list, w, h, boxes_xyxy):
    matched = [None]*len(boxes_xyxy)
    lm_boxes = []
    for pts in landmarks_list:
        xs = [p[0]*w for p in pts]; ys = [p[1]*h for p in pts]
        lm_boxes.append((int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))))
    for bi,(x1,y1,x2,y2) in enumerate(boxes_xyxy):
        best_iou, best_pts = 0.0, None
        for (bx1,by1,bx2,by2), pts in zip(lm_boxes, landmarks_list):
            ix1,iy1 = max(x1,bx1), max(y1,by1)
            ix2,iy2 = min(x2,bx2), min(y2,by2)
            inter = max(0,ix2-ix1)*max(0,iy2-iy1)
            union = (x2-x1)*(y2-y1) + (bx2-bx1)*(by2-by1) - inter + 1e-6
            iou = inter/union
            if iou > best_iou: best_iou, best_pts = iou, pts
        matched[bi] = best_pts
    return matched

# ---------------- Emotion model ----------------
class Conv2dSame(torch.nn.Conv2d):
    def calc_same_pad(self, i, k, s, d): return max((math.ceil(i/s)-1)*s + (k-1)*d + 1 - i, 0)
    def forward(self, x):
        ih, iw = x.size()[-2:]
        pad_h = self.calc_same_pad(ih, self.kernel_size[0], self.stride[0], self.dilation[0])
        pad_w = self.calc_same_pad(iw, self.kernel_size[1], self.stride[1], self.dilation[1])
        if pad_h>0 or pad_w>0:
            x = F.pad(x, [pad_w//2, pad_w-pad_w//2, pad_h//2, pad_h-pad_h//2])
        return F.conv2d(x, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups)

class Bottleneck(nn.Module):
    expansion = 4
    def __init__(self, in_channels, out_channels, i_downsample=None, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 1, stride=stride, padding=0, bias=False)
        self.batch_norm1 = nn.BatchNorm2d(out_channels, eps=1e-3, momentum=0.99)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding='same', bias=False)
        self.batch_norm2 = nn.BatchNorm2d(out_channels, eps=1e-3, momentum=0.99)
        self.conv3 = nn.Conv2d(out_channels, out_channels*self.expansion, 1, stride=1, padding=0, bias=False)
        self.batch_norm3 = nn.BatchNorm2d(out_channels*self.expansion, eps=1e-3, momentum=0.99)
        self.i_downsample = i_downsample
        self.stride = stride
    def forward(self, x):
        identity = x
        x = F.relu(self.batch_norm1(self.conv1(x)), inplace=True)
        x = F.relu(self.batch_norm2(self.conv2(x)), inplace=True)
        x = self.batch_norm3(self.conv3(x))
        if self.i_downsample is not None:
            identity = self.i_downsample(identity)
        x += identity
        return F.relu(x, inplace=True)

class ResNet(nn.Module):
    def __init__(self, ResBlock, layer_list, num_classes, num_channels=3):
        super().__init__()
        self.in_channels = 64
        self.conv_layer_s2_same = Conv2dSame(num_channels, 64, 7, stride=2, bias=False)
        self.batch_norm1 = nn.BatchNorm2d(64, eps=1e-3, momentum=0.99)
        self.relu = nn.ReLU(inplace=True)
        self.max_pool = nn.MaxPool2d(3, stride=2)
        self.layer1 = self._make_layer(ResBlock, layer_list[0], planes=64,  stride=1)
        self.layer2 = self._make_layer(ResBlock, layer_list[1], planes=128, stride=2)
        self.layer3 = self._make_layer(ResBlock, layer_list[2], planes=256, stride=2)
        self.layer4 = self._make_layer(ResBlock, layer_list[3], planes=512, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1,1))
        self.fc1 = nn.Linear(512*ResBlock.expansion, 512)
        self.relu1 = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(512, num_classes)
    def _make_layer(self, ResBlock, blocks, planes, stride=1):
        down = None
        if stride!=1 or self.in_channels != planes*ResBlock.expansion:
            down = nn.Sequential(
                nn.Conv2d(self.in_channels, planes*ResBlock.expansion, 1, stride=stride, padding=0, bias=False),
                nn.BatchNorm2d(planes*ResBlock.expansion, eps=1e-3, momentum=0.99)
            )
        layers = [ResBlock(self.in_channels, planes, i_downsample=down, stride=stride)]
        self.in_channels = planes*ResBlock.expansion
        for _ in range(blocks-1):
            layers.append(ResBlock(self.in_channels, planes))
        return nn.Sequential(*layers)
    def extract_features(self, x):
        x = self.relu(self.batch_norm1(self.conv_layer_s2_same(x)))
        x = self.max_pool(x)
        x = self.layer1(x); x = self.layer2(x); x = self.layer3(x); x = self.layer4(x)
        x = self.avgpool(x); x = x.reshape(x.shape[0], -1)
        x = self.fc1(x)
        return x
    def forward(self, x):
        x = self.extract_features(x)
        x = self.relu1(x)
        x = self.fc2(x)
        return x
def ResNet50(num_classes=7, channels=3): return ResNet(Bottleneck, [3,4,6,3], num_classes, channels)

class LSTMPyTorch(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm1 = nn.LSTM(input_size=512, hidden_size=512, batch_first=True, bidirectional=False)
        self.lstm2 = nn.LSTM(input_size=512, hidden_size=256, batch_first=True, bidirectional=False)
        self.fc = nn.Linear(256, 7)
        self.softmax = nn.Softmax(dim=1)
    def forward(self, x):
        x,_ = self.lstm1(x); x,_ = self.lstm2(x)
        x = self.fc(x[:, -1, :])
        return self.softmax(x)

class _PreprocessInput(nn.Module):
    def forward(self, t):               # t: (3,H,W), RGB
        t = t.to(torch.float32)
        # FIX: 입력이 0..1 범위이면 0..255로 보정 후 평균 감산
        if torch.max(t) <= 1.5:
            t = t * 255.0
        t = torch.flip(t, dims=(0,))    # RGB->BGR
        t[0] -= 91.4953; t[1] -= 103.8827; t[2] -= 131.0912
        return t
# FIX: ToTensor -> PILToTensor 로 변경하여 0..255 스케일 유지
_transform = transforms.Compose([transforms.Resize((224,224)), transforms.PILToTensor(), _PreprocessInput()])
def prepare_face(rgb_np): return _transform(Image.fromarray(rgb_np)).unsqueeze(0)

@torch.no_grad()
def load_emotion_models():
    device = torch.device(CFG.device)
    bb = ResNet50(num_classes=7).to(device).eval()
    lstm = LSTMPyTorch().to(device).eval()
    try:
        bb.load_state_dict(torch.load(CFG.emo_backbone_weights, map_location=device), strict=True)
    except Exception as e:
        print("[WARN] backbone weights load failed:", e)
    try:
        lstm.load_state_dict(torch.load(CFG.emo_lstm_weights, map_location=device), strict=True)
    except Exception as e:
        print("[WARN] lstm weights load failed:", e)
    return bb, lstm, device


# ---------------- Simple tracker ----------------
class Tracker:
    def __init__(self, max_age=30, dist_thresh=100):
        self.next_id = 0
        self.tracks = {}  # tid -> [center(x,y), age]
        self.max_age = max_age
        self.dist_thresh = dist_thresh
    def update(self, boxes_xyxy):
        ids = [-1]*len(boxes_xyxy)
        centers = np.array([[(x1+x2)/2,(y1+y2)/2] for x1,y1,x2,y2 in boxes_xyxy], dtype=np.float32)
        if len(self.tracks)==0:
            for i in range(len(centers)):
                ids[i] = self.next_id
                self.tracks[self.next_id] = [centers[i], 0]
                self.next_id += 1
            return ids
        tids = list(self.tracks.keys())
        prev = np.array([self.tracks[t][0] for t in tids], dtype=np.float32)
        if len(centers)==0:
            for tid in list(self.tracks.keys()):
                self.tracks[tid][1] += 1
                if self.tracks[tid][1] > self.max_age: del self.tracks[tid]
            return []
        D = np.linalg.norm(prev[:,None,:]-centers[None,:,:], axis=2)
        r,c = linear_sum_assignment(D)
        used = set()
        for ri,ci in zip(r,c):
            if D[ri,ci] <= self.dist_thresh:
                tid = tids[ri]; ids[ci] = tid
                self.tracks[tid] = [centers[ci], 0]; used.add(ci)
        for i in range(len(centers)):
            if i in used: continue
            tid = self.next_id; ids[i] = tid
            self.tracks[tid] = [centers[i], 0]; self.next_id += 1
        for tid in list(self.tracks.keys()):
            if tid not in ids:
                self.tracks[tid][1] += 1
                if self.tracks[tid][1] > self.max_age: del self.tracks[tid]
        return ids

# ---------------- State/metrics ----------------
class MetricState:
    def __init__(self, alpha=0.2):
        self.talk_ema = defaultdict(float)
        self.focus_ema = defaultdict(float)
        self.engage_ema = defaultdict(float)
        self.mouth_hist = defaultdict(lambda: deque(maxlen=5))
        self.alpha = alpha
    def update_scores(self, tid, EAR, MAR, yaw, pitch, dev, flow_std):
        self.mouth_hist[tid].append(MAR)
        mar_dyn = np.std(self.mouth_hist[tid]) if len(self.mouth_hist[tid])>=3 else 0.0
        talk = 0.6*np.tanh((MAR-0.3)*3) + 0.4*np.tanh(0.5*flow_std + 5*mar_dyn)
        talk = float(np.clip((talk+1)/2, 0, 1))
        front = np.exp(- (abs(yaw)/25 + abs(pitch)/20))
        eyes = np.clip((EAR-0.18)/0.12, 0, 1)
        gaze = np.exp(- (dev*6))
        focus = float(np.clip(0.5*front + 0.3*eyes + 0.2*gaze, 0, 1))
        engage = float(np.clip(0.5*focus + 0.3*talk + 0.2*(front*eyes), 0, 1))*100
        a = self.alpha
        self.talk_ema[tid]   = (1-a)*self.talk_ema[tid]   + a*talk
        self.focus_ema[tid]  = (1-a)*self.focus_ema[tid]  + a*focus
        self.engage_ema[tid] = (1-a)*self.engage_ema[tid] + a*(engage/100)
        return self.talk_ema[tid], self.focus_ema[tid], self.engage_ema[tid]*100

def draw_face_overlay(frame, box, tid, talk, focus, engage, emo_txt=None):
    x1,y1,x2,y2 = map(int, box)
    color = (0,255,0) if talk>0.6 else (255,255,0)
    cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)
    y_text = max(20, y1-8)
    main = f"ID {tid}  talk {talk:.2f}  focus {focus:.2f}  Eng {engage:.0f}"
    cv2.putText(frame, main, (x1, y_text), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 2)
    if emo_txt:
        cv2.putText(frame, emo_txt, (x1, y_text-18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,255,255), 2)
    return frame

class LiveAnalyticsPipeline:
    def __init__(self):
        # 모델 로딩
        self.yolo = YOLO(CFG.face_weights)
        self.emo_bb, self.emo_lstm, self.device = load_emotion_models()

        # 상태
        self.tracker = Tracker()
        self.state   = MetricState(alpha=CFG.ema_alpha)
        self.id2buf   = defaultdict(lambda: deque(maxlen=CFG.emo_seq_len))
        self.id2label = {}
        self.id2prob  = {}

        self.prev_gray = None
        self.frame_idx = 0

    def process_frame(self, frame_bgr):
        """
        frame_bgr: np.ndarray, BGR, (H,W,3)
        return: {'faces': [...]} 형태의 dict
        """
        frame = frame_bgr.copy()
        h, w  = frame.shape[:2]

        # 1) YOLO 얼굴 검출
        det = self.yolo(frame, imgsz=CFG.imgsz, conf=CFG.conf, verbose=False)[0]
        if det.boxes is not None and len(det.boxes) > 0:
            boxes_xyxy = det.boxes.xyxy.cpu().numpy().astype(int)
        else:
            boxes_xyxy = []
        ids = self.tracker.update(boxes_xyxy)

        # 2) FaceMesh
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = mp_mesh.process(rgb)
        all_land = []
        if res.multi_face_landmarks:
            for lm in res.multi_face_landmarks:
                all_land.append([(p.x, p.y) for p in lm.landmark])
        matched_lm = match_landmarks_to_boxes(all_land, w, h, boxes_xyxy)

        # 3) Optical flow
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        flow_mag_map = None
        if self.prev_gray is not None:
            flow = cv2.calcOpticalFlowFarneback(
                self.prev_gray, gray, None,
                0.5, 3, 15, 3, 5, 1.2, 0
            )
            flow_mag_map = np.sqrt(flow[...,0]**2 + flow[...,1]**2)
        self.prev_gray = gray

        faces_out = []

        # 4) 얼굴별 metric 계산
        for (x1,y1,x2,y2), tid, pts in zip(boxes_xyxy, ids, matched_lm):
            x1,y1,x2,y2 = int(x1), int(y1), int(x2), int(y2)

            if pts is None:
                faces_out.append({
                    "tid": int(tid),
                    "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                    "has_landmarks": False,
                })
                continue

            EAR = float(np.clip(eye_EAR(pts), 0, 1))
            MAR = float(np.clip(mouth_MAR(pts), 0, 1.5))
            yaw, pitch, _ = head_pose(pts, w, h)
            dev = gaze_center_deviation(pts)

            flow_std = 0.0
            if flow_mag_map is not None:
                mx1, my1 = max(0,y1), max(0,x1)
                mx2, my2 = min(h,y2), min(w,x2)
                roi = flow_mag_map[mx1:mx2, my1:my2]
                if roi.size > 0:
                    flow_std = float(np.std(roi))

            talk, focus, engage = self.state.update_scores(
                tid, EAR, MAR, yaw, pitch, dev, flow_std
            )

            emo_label = None
            emo_prob  = None
            emo_txt   = None

            if (self.frame_idx % max(1, CFG.emo_every)) == 0:
                xr1, yr1 = max(0,x1), max(0,y1)
                xr2, yr2 = min(w-1,x2), min(h-1,y2)
                if xr2 > xr1 and yr2 > yr1:
                    face_rgb = cv2.cvtColor(frame[yr1:yr2, xr1:xr2], cv2.COLOR_BGR2RGB)
                    x = prepare_face(face_rgb).to(self.device)
                    feats = torch.relu(self.emo_bb.extract_features(x))
                    self.id2buf[tid].append(feats.squeeze(0).detach().cpu().numpy())

            if len(self.id2buf[tid]) >= CFG.emo_seq_len:
                seq = torch.from_numpy(np.vstack(self.id2buf[tid])).unsqueeze(0).to(self.device)
                probs = self.emo_lstm(seq).squeeze(0)
                cls   = int(torch.argmax(probs).item())
                emo_label = CFG.emo_labels[cls]
                emo_prob  = float(probs[cls].item())
                emo_txt   = f"{emo_label} {emo_prob*100:.1f}%"
                self.id2label[tid] = emo_label
                self.id2prob[tid]  = emo_prob
            else:
                emo_txt = "warming…"

            faces_out.append({
                "tid": int(tid),
                "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                "has_landmarks": True,
                "EAR": EAR,
                "MAR": MAR,
                "yaw": yaw,
                "pitch": pitch,
                "gaze_dev": dev,
                "flow_std": flow_std,
                "talk": float(talk),
                "focus": float(focus),
                "engagement": float(engage),
                "emotion": emo_label,
                "emotion_prob": emo_prob,
                "emotion_txt": emo_txt,
            })

        self.frame_idx += 1
        return {"faces": faces_out}