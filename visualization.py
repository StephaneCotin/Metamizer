"""
helpers shared by the test_visualize_*.py scripts:
- live display can be turned off with --display=f (useful on servers / for long runs)
- frames can be exported to a video with --video=path.mp4 (works with or without display)
"""
import atexit
import io
import os
import warnings

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from get_param import params

if not params.display:
	# render off-screen: no windows are opened, plt.pause() only waits
	plt.switch_backend("Agg")
	warnings.filterwarnings("ignore", message=".*non-interactive.*")


class VideoRecorder:
	"""
	collect frames (matplotlib figures or RGB images) and write them to a video file (mp4, gif, ...).
	The file is finalized automatically when the script ends (also after Ctrl+C).
	"""
	
	def __init__(self, path, fps=25, dpi=None):
		self.path = path
		self.fps = fps
		self.dpi = dpi
		self.size = None
		self.n_frames = 0
		self.writer = None
		atexit.register(self.close)
	
	def _open(self):
		import imageio.v2 as imageio
		os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
		if self.path.lower().endswith(".gif"):
			self.writer = imageio.get_writer(self.path, mode="I", duration=1000/self.fps, loop=0)
		else:
			# imageio-ffmpeg ships its own ffmpeg binary (also for Apple Silicon), so nothing else needs to be installed
			self.writer = imageio.get_writer(self.path, fps=self.fps, codec="libx264", pixelformat="yuv420p", quality=8, macro_block_size=1)
	
	def add_image(self, image):
		"""
		:image: numpy array of shape h x w x 3 (uint8, or float in [0,1])
		"""
		image = np.asarray(image)
		if image.dtype != np.uint8:
			image = (255*np.clip(image, 0, 1)).astype(np.uint8)
		image = image[:, :, :3]
		if self.size is None:
			# yuv420p needs even width and height
			self.size = (image.shape[1]//2*2, image.shape[0]//2*2)
			self._open()
		if (image.shape[1], image.shape[0]) != self.size:
			image = np.asarray(Image.fromarray(image).resize(self.size, Image.BILINEAR))
		self.writer.append_data(image)
		self.n_frames += 1
	
	def add_figure(self, fig=None):
		"""
		render a matplotlib figure (default: current figure) and append it as a frame
		"""
		fig = plt.gcf() if fig is None else fig
		buffer = io.BytesIO()
		fig.savefig(buffer, format="png", dpi=self.dpi if self.dpi is not None else fig.dpi, facecolor="white")
		buffer.seek(0)
		self.add_image(np.asarray(Image.open(buffer).convert("RGB")))
	
	def close(self):
		if self.writer is not None:
			self.writer.close()
			self.writer = None
			print(f"saved video with {self.n_frames} frames to: {self.path}")


class _NoVideo:
	def add_image(self, image): pass
	def add_figure(self, fig=None): pass
	def close(self): pass


video = VideoRecorder(params.video, params.video_fps, params.video_dpi) if params.video else _NoVideo()
