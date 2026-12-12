"""Verifica que PyTorch ve la RTX 3060 y que FP16 funciona."""
import torch

print("PyTorch:", torch.__version__)
print("CUDA disponible:", torch.cuda.is_available())
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f"GPU: {p.name}  VRAM: {p.total_memory / 1024**3:.1f} GB")
    x = torch.randn(1024, 1024, device="cuda", dtype=torch.float16)
    print("Prueba FP16 OK:", (x @ x).shape)
else:
    print("PyTorch no ve la GPU: reinstala torch desde el índice cu124 (ver README).")
