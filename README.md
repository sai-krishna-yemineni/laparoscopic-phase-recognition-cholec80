# Laparoscopic Phase Recognition on Cholec80

End-to-end surgical phase recognition pipeline using a ResNet baseline (frame-level)
and planned CNN + Transformer model, with a FastAPI real-time inference server.

## Features

- Frame-level dataset loader for Cholec80 (CSV-based).
- ResNet baseline classifier (PyTorch).
- Training script with basic metrics.
- FastAPI endpoint for frame-level inference.

## Project Status

✅ Repo initialized  
🔄 Next steps:
- Add real Cholec80 CSV splits (train/val/test).
- Train the ResNet baseline.
- Save checkpoints and connect them to the API.
- Extend to CNN + Transformer temporal model.
