# import the necessary packages
from scipy.spatial import distance as dist
from collections import OrderedDict
import numpy as np
import cv2

class ColorLabeler:
	def __init__(self):
		# Define known colors as RGB tuples.
		# We use RGB here only as a convenient starting point — the values
		# will be converted to L*a*b* below before any comparison is done.
		colors = OrderedDict({
			"red": (255, 0, 0),
			"green": (0, 255, 0),
			"blue": (0, 0, 255)})

		# Allocate a tiny 3D array to hold our reference color swatches.
		# Shape is (num_colors, 1, 3) because cv2.cvtColor expects at least
		# a 2D image — this is the minimal "image" we can pass to it.
		self.lab = np.zeros((len(colors), 1, 3), dtype="uint8")
		self.colorNames = []

		# Populate the array with RGB values and record the color names
		# in the same order so indices stay aligned.
		for (i, (name, rgb)) in enumerate(colors.items()):
			self.lab[i] = rgb
			self.colorNames.append(name)

		# Convert our reference swatches from RGB → L*a*b*.
		#
		# WHY L*a*b* instead of plain RGB?
		# ─────────────────────────────────
		# RGB is a *device-dependent* model: the distance between two RGB
		# vectors does NOT reflect how different those colors look to a human.
		# For example, two shades of blue that look very similar may be far
		# apart in Euclidean RGB space, while two perceptually distinct colors
		# (e.g. yellow and orange) might be close.
		#
		# L*a*b* (CIELAB) is a *perceptually uniform* color space designed
		# so that equal numerical differences correspond to equal perceived
		# color differences.  Its three axes are:
		#   L* — lightness (0 = black, 100 = white)
		#   a* — green (negative) ↔ red/magenta (positive)
		#   b* — blue (negative) ↔ yellow (positive)
		#
		# Because it is device-independent and perceptually uniform, simple
		# Euclidean distance in L*a*b* is a much better proxy for "how
		# different do these colors look?" than the same distance in RGB.
		# This makes nearest-neighbor color classification far more robust
		# under varying lighting conditions.
		self.lab = cv2.cvtColor(self.lab, cv2.COLOR_RGB2LAB)

	def label(self, image, c):
		# Build a binary mask the same size as the image, filled with zeros.
		# Then fill the contour region with 255 (white) so we can isolate
		# just the pixels that belong to this shape.
		mask = np.zeros(image.shape[:2], dtype="uint8")
		cv2.drawContours(mask, [c], -1, 255, -1)

		# Erode the mask slightly to avoid picking up edge pixels that may
		# be a mix of the shape color and the background (anti-aliasing /
		# contour bleed).  Two iterations gives a small but reliable interior.
		mask = cv2.erode(mask, None, iterations=2)

		# Compute the mean L*a*b* color of all pixels inside the mask.
		# cv2.mean returns (mean_L, mean_a, mean_b, 0); we drop the alpha.
		mean = cv2.mean(image, mask=mask)[:3]

		# initialize the minimum distance found thus far
		minDist = (np.inf, None)

		# Compare the measured mean color against every reference swatch
		# using Euclidean distance in L*a*b* space.
		# The smallest distance identifies the closest perceptual match.
		for (i, row) in enumerate(self.lab):
			# row[0] is the 3-element L*a*b* vector for reference color i
			d = dist.euclidean(row[0], mean)

			# Keep track of whichever reference color is closest so far
			if d < minDist[0]:
				minDist = (d, i)

		# Return the name of the color with the smallest L*a*b* distance
		return self.colorNames[minDist[1]]
