"""Prepare local Middlebury inputs for Colab; do not commit the archive."""
import zipfile
from edge_gate import read

with zipfile.ZipFile('stereo_inputs.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
    for scene in ('barn1', 'barn2', 'bull', 'sawtooth'):
        for key in ('im2.ppm', 'im6.ppm', 'disp2.pgm'):
            read(scene, key)
            archive.write(scene + '_' + key)
