"""Turns videos/*.mp4 into GIFs, which GitHub displays inside the README."""
import glob
import imageio.v3 as iio
from moviepy import VideoFileClip

for path in glob.glob("videos/*.mp4"):
    with VideoFileClip(path) as clip:
        frames = list(clip.iter_frames())
    iio.imwrite(path[:-4] + ".gif", frames, duration=200, loop=0)
    print(path[:-4] + ".gif")