import cv2, sys, os
vid = r"data/uploads/麻将素材1.mp4"
out = r"outputs/failure_audit_20261220/frames"
times = [float(x) for x in sys.argv[1:]]
cap = cv2.VideoCapture(vid)
fps = cap.get(cv2.CAP_PROP_FPS)
cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
cur = 0
targets = sorted([(int(round(t*fps)), t) for t in times])
for fi, t in targets:
    cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
    ok, img = cap.read()
    if not ok:
        print("FAIL", t); continue
    name = os.path.join(out, f"f_{t:07.2f}s.jpg")
    cv2.imwrite(name, img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("ok", t, fi, img.shape)
