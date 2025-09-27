import os
import numpy as np
import imageio
import clip
import torch
from PIL import Image
from tqdm import tqdm
import thop
path = '/home/liujianzhi/data/new/LVDM-main/videos/MSR-VTT'
filter_keys = ['_ren_', '.gif']
device = 'cuda:9'
num = 100
gifpaths = []
print(path)
for image_name in os.listdir(path):
    if np.array([filter_key in image_name for filter_key in filter_keys]).all():
        gifpaths.append(os.path.join(path, image_name))


def read_gif_convert_to_numpy(gif_path):
    gif = imageio.get_reader(gif_path)
    frames = [np.array(frame) for frame in gif]
    stacked_frames = np.stack(frames, axis=0)
    return stacked_frames



tc_score = []
ic_score = []
fvd_score = []
allgifs = torch.tensor([])
model_name = 'ViT-B-32'
model, preprocess= clip.load("ViT-B/16", device=device)
gifpaths = gifpaths[::len(gifpaths)//num]
model = model.to(device)
gifpaths = gifpaths[:]
for image_path in tqdm(gifpaths):
    # try:
    filename = image_path.split('/')[-1]
    try:
        _, _, _,  _, caption = filename[:-4].split('_')
    except:
        _, _, _, caption = filename[:-4].split('_')
    # if 'horse' not in text:
    #     continue
    # print(text)
    gifs = read_gif_convert_to_numpy(image_path)
    # allgifs = torch.cat((allgifs, torch.tensor(gifs).unsqueeze(0)), dim=0)
    with torch.no_grad():
        text = clip.tokenize(caption).to(device)
        img = []
        for gif in gifs:
            # print(processor(Image.fromarray(gif), return_tensors="pt")['pixel_values'])
            img.append(preprocess(Image.fromarray(gif)).unsqueeze(0).to(device))
        img = torch.cat(img)
        img_features = model.encode_image(img)
        text_features = model.encode_text(text)
        img_features = img_features / img_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        logit_scale = model.logit_scale.exp()
        score = logit_scale * img_features @ text_features.T

        # score, _ = model.get_logits(img, text)
        # score = (100.0 * img_features @ text_features.T)
        score = torch.clamp(score, min=0)
        tc_score.append(score.cpu().mean().item())
        # temp = []
        # for i in range(len(img_features) - 1):
        #     temp.append(((img_features[i].unsqueeze(0) @ img_features[i + 1].unsqueeze(1))).cpu().mean().item())
        # ic_score.append(np.array(temp).mean().item())
    # except:
    #     pass

# num = len(allgifs)

# print(np.array(tc_score).mean(), np.array(ic_score).mean())
print(np.array(tc_score).mean())
# def video_to_tensor(path, num_frames=16, resize_shape=(256, 256)):
#     reader = imageio.get_reader(path)
#     frames = []

#     try:
#         for i, frame in enumerate(reader):
#             if i >= num_frames:
#                 break
#             frame = torch.from_numpy(frame).permute(2, 0, 1) / 255  # 转换为CHW格式，保持为整数
#             frame = torch.nn.functional.interpolate(frame.unsqueeze(0).float(), size=resize_shape, mode='bilinear').squeeze(0)
#             frames.append(frame)
#     finally:
#         reader.close()

#     frames_tensor = torch.stack(frames)
#     return frames_tensor


# video_path = 'datasets/UCF-101/test.txt'
# paths = []
# with open(video_path) as f:
#     for line in f:
#         paths.append(os.path.join('datasets/UCF-101', line.split('\n')[0]))
# paths = paths[::len(paths) // num]
# video = torch.tensor([])
# for p in paths:
#     video = torch.cat((video, video_to_tensor(p).unsqueeze(0)), dim=0)
# with torch.no_grad():
#     allgifs = allgifs.permute(0,1,4,2,3) / 255
#     print(allgifs.shape, video.shape)
#     print(calculate_fvd(allgifs[:num,...], video[:num,...], device=device, method='videogpt')['value'][16])