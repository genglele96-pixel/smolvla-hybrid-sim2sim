"""MP4 recording and trial output shared by the RoboTwin and MuJoCo evaluators."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

CAMERAS = ('head_camera', 'left_camera', 'right_camera')


def save(path, data):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def encoder_paths(folder):
    if folder:
        return tuple(str(Path(folder) / (name + ('.exe' if os.name == 'nt' else ''))) for name in ['ffmpeg', 'ffprobe'])
    paths = tuple(shutil.which(name) for name in ['ffmpeg', 'ffprobe'])
    if not all(paths):
        raise FileNotFoundError('Specify the directory containing ffmpeg and ffprobe with --ffmpeg-bin')
    return paths


def checked_images(scene, np):
    images = scene.rgb()
    for camera in CAMERAS:
        image = images[camera]
        if image.dtype != np.uint8 or image.shape != (240, 320, 3):
            raise ValueError(f'Unexpected RGB image from {camera}: {image.shape}, {image.dtype}')
    return images


def draw_frame(scene, images, seed, step, cv2, np):
    # Copy camera pixels before drawing. The policy receives the original, unannotated RGB.
    views = [('Overview', scene.overview_rgb()), ('Head', images['head_camera']),
             ('Left wrist', images['left_camera']), ('Right wrist', images['right_camera'])]
    tiles = []
    for label, image in views:
        if image.dtype != np.uint8 or image.shape != (240, 320, 3):
            raise ValueError(f'Unexpected video image for {label}: {image.shape}')
        tile = np.empty((262, 320, 3), dtype=np.uint8)
        tile[:22] = (33, 36, 39)
        tile[22:] = image
        cv2.putText(tile, label, (7, 16), cv2.FONT_HERSHEY_SIMPLEX, .48, (245, 245, 245), 1, cv2.LINE_AA)
        tiles.append(tile)
    out = np.vstack((np.hstack(tiles[:2]), np.hstack(tiles[2:])))
    cv2.putText(out, f'Seed {seed}   Step {step}', (115, 16), cv2.FONT_HERSHEY_SIMPLEX, .43,
                (215, 220, 225), 1, cv2.LINE_AA)
    return out


def encoder(ffmpeg, path, first):
    h, w = first.shape[:2]
    return subprocess.Popen([ffmpeg, '-hide_banner', '-nostdin', '-v', 'error', '-n', '-f', 'rawvideo',
                             '-pix_fmt', 'rgb24', '-s:v', f'{w}x{h}', '-framerate', '10', '-i', '-',
                             '-an', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-threads', '2', '-preset',
                             'veryfast', '-crf', '20', '-movflags', '+faststart', str(path)], stdin=subprocess.PIPE)


def verify_video(ffmpeg, ffprobe, path, frames, shape):
    probe = subprocess.run([ffprobe, '-v', 'error', '-select_streams', 'v:0', '-count_frames',
                            '-show_entries', 'stream=codec_name,width,height,nb_read_frames', '-of', 'json',
                            str(path)], stdout=subprocess.PIPE, check=True)
    stream, = json.loads(probe.stdout)['streams']
    if (stream['codec_name'], int(stream['nb_read_frames']), stream['height'], stream['width']) != (
            'h264', frames, *shape[:2]):
        raise RuntimeError(f'Invalid recording: {stream}, expected {frames} frames of {shape}')
    subprocess.run([ffmpeg, '-hide_banner', '-nostdin', '-v', 'error', '-xerror', '-i', str(path),
                    '-map', '0:v:0', '-f', 'null', '-'], check=True)


@contextmanager
def exclusive_run(out):
    # OS locks are released on process exit, including a crashed supervisor.
    marker = out / '.supervisor.lock'
    lock = marker
    if os.name == 'nt':
        # WSL UNC shares reject Windows byte-range locks. Lock a local file keyed to the output.
        run_key = hashlib.sha256(os.path.normcase(str(out.resolve())).encode('utf-8')).hexdigest()
        lock = Path(tempfile.gettempdir()) / f'robotwin_rollout_{run_key}.lock'
    with lock.open('a+b') as handle:
        if not handle.tell():
            handle.write(b'0')
            handle.flush()
        handle.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            marker.touch(exist_ok=True)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
