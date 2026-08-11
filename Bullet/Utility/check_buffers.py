import torch
state_dict = torch.load("./saved_weights/action_head_Bullet_BC_best.pt", map_location="cpu")
if "alpha_bar" in state_dict:
    alpha_bar = state_dict["alpha_bar"]
    print("alpha_bar dtype:", alpha_bar.dtype)
    print("alpha_bar values:", alpha_bar[:10].tolist())
    print("alpha values:", state_dict["alpha"][:10].tolist())
    print("beta values:", state_dict["beta"][:10].tolist())
else:
    print("alpha_bar not found in state dict!")
