"""Review copy only. Map video reception times onto WAV clock via logged loud audio blocks."""
from pathlib import Path
import csv,sys,wave,subprocess
import numpy as np
import cv2
d=Path(sys.argv[1])
def rows(name):
    with (d/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
with wave.open(str(d/'client_audio.wav')) as w:
    assert w.getframerate()==48000 and w.getnchannels()==1
    a=np.frombuffer(w.readframes(w.getnframes()),'<i2').astype(float)
r=np.sqrt((a.reshape(-1,960)**2).mean(1))
activity=rows('client_audio_activity.csv')
assert len(activity)>0 and np.allclose(r[r>=262],[float(x['rms']) for x in activity],atol=.001)
pos=np.flatnonzero(r>=262)*.02
times=np.array([float(x['elapsed_s']) for x in activity])
vt=np.array([float(x['elapsed_s']) for x in rows('client_video_frames.csv')])
print('audio seconds, loud blocks seconds, anchor offset range',len(a)/48000,len(pos)*.02,min(times-pos),max(times-pos))
v=cv2.VideoCapture(str(d/'client_video.mp4'))
assert int(v.get(7))==len(vt)
width,height=int(v.get(3)),int(v.get(4))
clock=np.arange(0,len(a)/48000,.04)
targets=np.searchsorted(vt,clock+np.interp(clock,pos,times-pos),side='right')-1
cmd=['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'{width}x{height}','-r','25','-i','pipe:0','-i',str(d/'client_audio.wav'),'-c:v','libx264','-threads','4','-preset','veryfast','-crf','18','-pix_fmt','yuv420p','-c:a','aac','-movflags','+faststart',str(d/'review.mp4')]
with subprocess.Popen(cmd,stdin=subprocess.PIPE) as p:
    idx=-1
    for target in np.maximum.accumulate(targets.clip(0,len(vt)-1)):
        while idx<target:
            ok,frame=v.read()
            assert ok
            idx+=1
        p.stdin.write(frame.tobytes())
    p.stdin.close()
    assert p.wait()==0
