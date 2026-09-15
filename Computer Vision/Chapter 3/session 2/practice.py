# USAGE
# python 04_train.py

import cv2
import argparse

import numpy as np

# ------------------- Circle -------------------
height,width=400,400
output = np.zeros((height,width,3), np.uint8)   # (rows, cols, channels)
for i in range(0,220,20):
	# a centre point is (x, y) -> (column, row) -> (width//2, height//2)
	cv2.circle(output, (width//2, height//2), i, (255, 255, 255), 1)
cv2.imshow('circle', output)
cv2.waitKey(0)

####
height,width=300,300
output = np.zeros((height,width,3), np.uint8)
colors=[[0,0,255],[255,255,255],[0,255,0],[0,0,0],[255,0,0],[255,192,203]]
index=0
# 3 bands down the image and 2 across it: i walks the rows, j walks the columns
for i in range(0,height,height//3):
	for j in range(0,width,width//2):
		output[i:(i+height//3), j:(j+width//2)] = colors[index]
		index+=1

cv2.imshow('circle', output)
cv2.waitKey(0)
