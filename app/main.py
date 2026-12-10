import io, json
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image
from torchvision import models, transforms as T

ck = torch.load("model/model.pt", map_location="cpu", weights_only=True)
net = models.resnet50()
net.fc = torch.nn.Linear(net.fc.in_features, len(ck["classes"]))
net.load_state_dict(ck["state_dict"]); net.eval()
tf = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
app = FastAPI()

@app.get("/accuracy")
def accuracy():
    with open("model/metrics.json") as f:
        return json.load(f)

@app.post("/predict")
def predict(image: UploadFile = File(...)):
    try:
        img = Image.open(io.BytesIO(image.file.read())).convert("RGB")
    except Exception:
        raise HTTPException(400, "invalid image")
    with torch.inference_mode():
        p = net(tf(img).unsqueeze(0)).softmax(1)[0]
    i = int(p.argmax())
    return {"label": ck["classes"][i], "confidence": round(float(p[i]), 4)}
