# This folder contains the codes used in post processing of the layerwise images.

Edge tracking+3D_reconstruction.py : This file can check for layerwise changes in the thin wall printing and plot shift per layer. Also it created 3D step file from the tracked layer.

Edge tracking+3D_reconstruction_V2.py : Image roatation logic corrected. The change does not affect the detection original logic. Maintained constant search parameters for 0.2 mm to 1 mm thick walls. Global edge detection images are saved in panels. 10 wall images are saved in 1 panel. Total 4 images are created containing 40 individual images.


Edge tracking+3D_reconstruction_V3.py : All the post processing images are stored in the 16bit format and 600dpi. Thickness of the red, blue and green lines is increased to make it visible in edge overlays. 

Edge tracking+3D_reconstruction_V4.py : Edge overlay images are stored in a panel containing 10 layers per image panel.