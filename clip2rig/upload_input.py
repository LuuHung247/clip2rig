"""Reading a video somebody sent: which files ffmpeg may open, how much it may make of one, and when it is
taken for stuck."""

from contextlib import contextmanager
import errno
from pathlib import Path
import shutil
from threading import Event, Thread
import time

# Self-contained video files, by ffprobe's names. A playlist (hls, dash, concat, imf, sdp) names other files to open.
FORMATS = (
    "mov,mp4,matroska,webm,avi,mpegts,mpeg,flv,live_flv,kux,asf,asf_o,mxf,ogg,rm,ivr,wtv,nut,nsv,nuv,dv,gxf,lxf,swf,"
    "gif,apng,jpeg_pipe,png_pipe,ivf,obu,av1,h261,h263,h264,hevc,vvc,m4v,mpegvideo,mjpeg,mjpeg_2000,mpjpeg,"
    "vc1,vc1test,dirac,dnxhd,cavsvideo,avs2,avs3,evc,yuv4mpegpipe,cine,ser,r3d,dhav,ifv,iv8,luodat,"
    "mxg,ty,pva,pmp,mods,moflex,vividas,vivo,"
    # animations and films out of games
    "flic,smk,bink,roq,4xm,anm,bethsoftvid,bfi,c93,cdxl,dfa,dsicin,dxa,ea,film_cpk,filmstrip,gdv,hnm,idcin,ipmovie,"
    "iss,jv,lvf,mm,mtv,mv,mvi,paf,psxstr,rl2,rpl,sga,siff,smjpeg,smush,thp,tiertexseq,tmv,vmd,wc3movie,wsvqa,xmv,yop"
)
OPTIONS = ("-format_whitelist", FORMATS)     # goes before the -i
PROBE_SECONDS = 60
# Moving the index of a long film to its front reports nothing: minutes on a slow disk.
STALLED_SECONDS = 600
MAX_SECONDS = 3600                  # 216000 frames at 60 a second, the most a preview has
MAX_PIXELS = 8192 * 4320            # 8K, lying or standing
TIME_LIMIT = ("-t", str(MAX_SECONDS + 1))   # an output option: a file can be longer than it says
KEEP_FREE = 1 << 30                 # bytes of the disk an upload and its preview leave free


class Stalled(RuntimeError):
    pass


def check_size(seconds, width=0, height=0):
    if seconds > MAX_SECONDS + .5:      # the preview's length is rounded to its frames
        raise ValueError(f"The video is {seconds / 60:.0f} minutes long, over the {MAX_SECONDS // 60} minute limit. "
                         "Cut it into shorter parts, then upload again.")
    if width * height > MAX_PIXELS:
        raise ValueError(f"The {width}×{height} picture is too large, the limit is 8K (8192×4320). "
                         "Make the video smaller, then upload again.")


def room(folder):
    """Bytes that may still be written on the disk of `folder`."""
    return shutil.disk_usage(folder).free - KEEP_FREE


def check_disk(folder):
    if room(folder) <= 0:
        raise OSError(errno.ENOSPC, "The disk is nearly full", str(folder))


def within_disk(command):
    """The ffmpeg call, told to stop before the disk of its output is full: check_disk says so afterwards."""
    folder = Path(command[-1]).parent
    check_disk(folder)
    return [*command[:-1], "-fs", str(room(folder)), command[-1]]


@contextmanager
def not_stalled(*processes, seconds=None):
    """Yields a function to call at every sign of progress; without one for `seconds` the processes are killed
    and the block ends in Stalled."""
    seconds = STALLED_SECONDS if seconds is None else seconds
    last, done, stuck = [time.monotonic()], Event(), Event()

    def moved():
        last[0] = time.monotonic()

    def watch():
        while not done.wait(max(0, last[0] + seconds - time.monotonic())):
            if time.monotonic() - last[0] >= seconds:
                stuck.set()
                for process in processes:
                    process.kill()
                return

    watcher = Thread(target=watch, daemon=True)
    watcher.start()
    try:
        try:
            yield moved
        finally:
            done.set()
            watcher.join()
    except Exception:
        if not stuck.is_set():
            raise
    if stuck.is_set():
        raise Stalled(f"No progress for {seconds:g} s")
