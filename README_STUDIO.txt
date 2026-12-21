Dashcam Studio: one website, two pages

  Frame Delay Studio   http://127.0.0.1:5000/            (your existing site, unchanged)
  Pedestrian Studio    http://127.0.0.1:5000/pedestrian  (new)

Install: copy everything in this zip into your project root (the folder with common, modules, tools).
  app.py and web\index.html are your original files from common.zip, unchanged
  (web\index.html is "index (5).html" renamed, because app.py looks for web\index.html).
  If you already have them there, keep yours: they are identical.

Run (PowerShell, from the project root):
  pip install flask
  python studio.py
  python studio.py --videos "C:\path\to\videos"     (optional: another video folder)

"python app.py" still starts the old site alone, exactly as before.

Pedestrian Studio: choose a video (the same folder / file you chose in the Frame Delay Studio), press "Load frames"
(done once per video), click the path on a frame, choose the pedestrian ZIP and look, "Check placement", "Generate video".
Output: data\jobs\<video name>\output\final_<time>.mp4. Each run keeps its command, so you can compare runs.
