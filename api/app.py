import io
import torch
from fastapi import FastAPI, UploadFile, File
from PIL import Image
from torchvision import transforms

from src.models.resnet_baseline import ResNetBaseline

app = FastAPI(title="Surgical Phase Recognition API")

device = "cuda" if torch.cuda.is_available() else "cpu"
num_classes = 7

model = ResNetBaseline(num_classes=num_classes, pretrained=False)
# Will load weights later once you've trained:
# model.load_state_dict(torch.load("checkpoints/resnet_baseline.pth", map_location=device))
model.to(device)
model.eval()

preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

PHASE_NAMES = [
    "Phase_0",
    "Phase_1",
    "Phase_2",
    "Phase_3",
    "Phase_4",
    "Phase_5",
    "Phase_6",
]


@app.post("/predict")
async def predict_phase(file: UploadFile = File(...)):
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")
    x = preprocess(image).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0]
        pred_idx = int(torch.argmax(probs).item())
        pred_phase = PHASE_NAMES[pred_idx]
        confidence = float(probs[pred_idx].item())

    return {"phase": pred_phase, "confidence": confidence}
