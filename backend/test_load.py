import torch
from model_defs import UNet, EDESLSTM

if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")
print(f"Device: {device}")

# segmentation model
seg_model = UNet().to(device)
seg_model.load_state_dict(torch.load("models/lv_joint_finetuned.pth", map_location=device))
seg_model.eval()
n_params = sum(p.numel() for p in seg_model.parameters())
print(f"UNet Loaded: {n_params/1e6:.2f}M parametre")

# lstm model
lstm_model = EDESLSTM().to(device)
lstm_model.load_state_dict(torch.load("models/lstm_ed_es.pth", map_location=device))
lstm_model.eval()
print("LSTM/Peak-Detection Loaded")

with torch.no_grad():
    fake_frame = torch.rand(1, 1, 112, 112).to(device)
    seg_out = seg_model(fake_frame)
    print(f"UNet shape: {tuple(seg_out.shape)}  (exp: (1, 1, 112, 112))")

    fake_series = torch.rand(1, 50, 4).to(device)
    lstm_out = lstm_model(fake_series)
    print(f"LSTM output: {tuple(lstm_out.shape)}  (exp: (1, 50, 2))")

print("\nDone..")