import cv2
from insightface.app import FaceAnalysis

app = FaceAnalysis(providers=['CPUExecutionProvider'])
app.prepare(ctx_id=-1, det_size=(640, 640))

img = cv2.imread('test.jpg')
faces = app.get(img)

for face in faces:
    print("Bbox:", face.bbox)
    print("Embedding shape:", face.embedding.shape)
