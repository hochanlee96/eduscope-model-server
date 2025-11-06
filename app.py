# model-server/app.py
from flask import Flask, request, jsonify
from flask_cors import CORS
import base64, io
import numpy as np
import cv2
from PIL import Image

from pipeline import LiveAnalyticsPipeline  # 👈 방금 만든 클래스

app = Flask(__name__)
CORS(app)

pipeline = LiveAnalyticsPipeline()  # 서버 시작 시 모델/상태 로딩

@app.route("/infer", methods=["POST"])
def infer():
    data = request.get_json()
    if not data or "image" not in data:
        return jsonify({"error": "no image"}), 400

    img_b64 = data["image"]

    if "," in img_b64:
        _, encoded = img_b64.split(",", 1)
    else:
        encoded = img_b64

    try:
        img_bytes = base64.b64decode(encoded)
        pil = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    except Exception:
        return jsonify({"error": "invalid image"}), 400

    frame_rgb = np.array(pil)
    frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

    # 핵심: 파이프라인에 프레임 한 장 던지기
    results = pipeline.process_frame(frame_bgr)

    return jsonify(results)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)