"""Sapiens2 keypoints308 (sapiens2_1b pose + DETR person box, same models/thresholds as FaceView's process_sequence_sapiens.py) on the selected-camera Multiface images.
usage: mf_sapiens.py CAPTURE   -> multiface_run2/sapiens/<cap>.npz  (kps (C,F,308,2) native px, scores (C,F,308), cams, frames)"""
import os, sys, json, time
from pathlib import Path
FV = Path("/project/6108553/niwri/nersemble-stuff/FaceView"); sys.path.insert(0, str(FV / "sapiens2")); sys.path.insert(0, str(FV))
import numpy as np, cv2, torch
from PIL import Image
from transformers import DetrForObjectDetection, DetrImageProcessor
from sapiens.pose.models import init_model
from sapiens.pose.datasets import parse_pose_metainfo, UDPHeatmap
from sapiens.pose.evaluators import nms
CK = Path("/datasets/nersemble-data/models/sapiens2_host"); ROOT = FV / "sapiens2" / "sapiens" / "pose"
CFG = ROOT / "configs/keypoints308/shutterstock_goliath_3po/sapiens2_1b_keypoints308_shutterstock_goliath_3po-1024x768.py"; META = ROOT / "configs/_base_/keypoints308.py"
DET = CK / "detector" / "detr-resnet-101-dc5"; POSE = CK / "pose" / "sapiens2_1b_pose.safetensors"; dev = "cuda:0"; REDETECT = 25
cap = sys.argv[1]; ent = cap.split("MF")[-1]; meta = json.load(open(f"/scratch/niwri/multiface_ava_v2/{cap}/multiface_meta.json"))
sen = meta["sentence"]; base = sorted(Path(f"/scratch/niwri/multiface/{ent}").glob("m--*"))[0] / "images" / sen
import csv; frames = [r["frame_id"].strip().zfill(6) for r in csv.DictReader(open(f"/scratch/niwri/multiface_ava_v2/{cap}/decoder/frame_list.csv"))]; cams = meta["cameras"]
proc = DetrImageProcessor.from_pretrained(str(DET)); det = DetrForObjectDetection.from_pretrained(str(DET)).eval().to(dev)
model = init_model(str(CFG), str(POSE), device=dev); model.pose_metainfo = parse_pose_metainfo(dict(from_file=str(META)))
assert model.cfg.codec.pop("type") == "UDPHeatmap"; model.codec = UDPHeatmap(**model.cfg.codec)
ac = lambda: torch.autocast(device_type="cuda", dtype=torch.float16)
def bbox_of(bgr):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB); inp = proc(images=Image.fromarray(rgb), return_tensors="pt").to(dev)
    with torch.no_grad(), ac(): out = det(**inp)
    res = proc.post_process_object_detection(out, target_sizes=torch.tensor([rgb.shape[:2]], device=dev), threshold=0.3)[0]; m = res["labels"] == 1
    b = res["boxes"][m].float().cpu().numpy(); s = res["scores"][m].float().cpu().numpy()
    if len(b) == 0: h, w = rgb.shape[:2]; return np.array([0, 0, w - 1, h - 1], np.float32)
    bb = np.concatenate([b, s.reshape(-1, 1)], 1); k = bb[nms(bb, 0.3)]; return k[np.argmax(k[:, 4])][:4].astype(np.float32)
def kps_of(bgr, bbox):
    data = model.data_preprocessor(model.pipeline(dict(img=bgr, bbox=bbox[None], bbox_score=np.ones(1, np.float32))))
    with torch.no_grad(), ac(): pred = model(data["inputs"]).float().cpu().numpy()
    k, s = model.codec.decode(pred[0]); mt = data["data_samples"]["meta"]
    return (k / mt["input_size"] * mt["bbox_scale"] + mt["bbox_center"] - 0.5 * mt["bbox_scale"])[0], s[0]
K = np.zeros((len(cams), len(frames), 308, 2), np.float32); S = np.zeros((len(cams), len(frames), 308), np.float32); t0 = time.time(); boxes = np.zeros((len(cams), len(frames), 4), np.float32)
for ci, c in enumerate(cams):
    bb = None
    for fi, f in enumerate(frames):
        img = cv2.imread(str(base / c / f"{f}.png"))
        if img is None: print("MISSING", c, f, flush=True); continue
        if bb is None or fi % REDETECT == 0: bb = bbox_of(img)
        K[ci, fi], S[ci, fi] = kps_of(img, bb); boxes[ci, fi] = bb
    print(cap[-9:], "cam", c, "done", round(time.time() - t0), "s", flush=True)
np.savez(f"/scratch/niwri/multiface_run2/sapiens/{cap}.npz", kps=K, scores=S, cams=np.array(cams), frames=np.array(frames), boxes=boxes); print("DONE", cap, flush=True)
