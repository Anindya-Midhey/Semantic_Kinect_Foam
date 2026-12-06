# Semantic Kinect Foam

I used an Azure Kinect DK to record a room and built a 3D model of it with Semantic Foam. The model divides the room into small regions called Voronoi cells. It learns what these cells look like and uses them to tell objects apart. [Original Semantic Foam paper]([https://openaccess.thecvf.com/content/CVPR2026/html/Sharafeldin_Semantic_Foam_Unifying_Spatial_and_Semantic_Scene_Decomposition_CVPR_2026_paper.html](https://semanticfoam.github.io/))

When I removed an object from the model, I could still see a dark mark where it had been. I added a repair step that uses nearby cells to fill this mark. I also made a tool that lets me click a spot and place a copy of an object there.

**Anindya Midhey**

**Supervisor** Tamal Maharaj (RKMVERI)

[Project report (PDF)](Semantic_Kinect_Foam_Report_pdf.pdf)

## What I did

- **Built the room model.** I used color images, camera positions and 3D points from COLMAP, and object masks from SAM2 (Segment Anything Model Version 2). A mask shows which pixels belong to an object. I linked the masks across images so that the same object could have the same ID in different views.
- **Extracted and removed objects by ID.** The extraction tool makes a video that goes around the object and shows it on a white background. The removal tool takes out the cells linked to that ID and rebuilds the scene.
- **Repaired the mark left after removal.** This mark is called the footprint. The repair tool estimates the surface below the object. It uses nearby cells to fill the area with similar color and density. It also fills small gaps that are still visible in the output images.
- **Placed a copy at a marked point.** The editor uses depth from the 3D model to work out where I clicked. It estimates the center of the object's base and moves a copy so that the base meets that point. The first object stays in its original place.

## Results for my room

COLMAP found camera positions for 2,760 images. I used 2,415 of these images to train the room model. I used the other 345 to check the color images made by the model and checked the object labels on 173 of them. COLMAP and the mask relabeling step also used the test images during data preparation.

| Measure | Earlier run | Corrected run |
| --- | ---: | ---: |
| Mapped pixel accuracy ↑ | 33.05% | **76.83%** |
| Mapped mIoU ↑ | 0.0088 | **0.3449** |
| PSNR (dB) ↑ | **27.1184** | 26.6098 |
| SSIM ↑ | 0.8792 | **0.8855** |
| LPIPS ↓ | 0.3710 | **0.3312** |

The first two scores compare the model's object labels with the relabeled SAM2 masks. I matched each ID given by the model to the SAM2 ID that shared the most pixels with it. The last three scores compare the colors and details in the model's images with the original images. In the corrected run, I changed the masks, made neighboring cells more similar during training, and increased the target number of cells and the batch sizes. The report shows the room and the results of the edits. [Project report (PDF)](Semantic_Kinect_Foam_Report_pdf.pdf)

## What you need to run it

This repository has the Python code, settings, saved scores, and project report. You need to prepare the images and masks yourself. You also need to train a model or have the two saved files from a trained model.

1. Set up PyTorch with CUDA on Linux. Build the Semantic Foam version of `radfoam`. This version lets the code read object labels from the model. [Semantic Foam setup guide](https://github.com/AmrMSharafeldin/semanticfoam#getting-started)
2. Install these extra Python packages and check that PyTorch can see your GPU.

   ~~~bash
   python -m pip install fpsample lpips fastapi uvicorn
   python -c "import torch, radfoam; print('CUDA available:', torch.cuda.is_available())"
   ~~~

3. Install FFmpeg with the `libx264` encoder to save videos.

### Prepare the data

Open Bash in the main folder of the repository. Change `DATA` if you store your data somewhere else. `RUN` is where the room settings save the trained model.

~~~bash
DATA="$PWD/data"
RUN=output/room_fixed
~~~

The room settings use images from one camera at half the original width and height. Each mask should have the same size and filename as its image. Put the files in this layout:

~~~text
data/
  images_2/       Color images at half size
  object_mask_2/  8-bit object masks at half size
  sparse/0/       Camera information and 3D points from COLMAP
  sam2_masks_raw/ Full-size SAM2 masks for the relabeling step
~~~

For a new video, save the color frames as images, run COLMAP, and make masks with SAM2. If you already have masks with matching IDs across the images, put them in `object_mask_2/`. If you have raw SAM2 masks, put them in `sam2_masks_raw/` and run:

~~~bash
python tools/relabel_consistent.py "$DATA"
~~~

The script saves the new masks in `object_mask_2/`. In these masks, `0` means background, `1–254` are object IDs, and `255` marks pixels to skip during training.

### Train and test the model

~~~bash
python code/train.py -c code/configs/room_fixed.yaml --data_path "$DATA"
python code/test.py -c "$RUN/config.yaml" --data_path "$DATA"
python code/eval_seg.py -c "$RUN/config.yaml" --data_path "$DATA"
~~~

The first command trains the model and saves it in `output/room_fixed/`. The next two check the color images and object labels. Before you run either test or open a viewer, check that the run folder has `config.yaml`, `checkpoints/model.pt`, and `checkpoints/classifier.pt`.

If you already have a trained model, set `RUN` to its folder and set `data_path` in its `config.yaml` to your data folder. The older settings and scores in `code/output/` are there for reference.

I used 900,000 color samples and 900,000 object-label samples per batch. The code picks the color rays and labels from separate shuffled lists. It is still unclear whether every ray gets the label for the same pixel during training.

## Open and edit the 3D scene

Run this command from the main folder of the repository so Python can find the viewers. If your viewer runs on a remote computer, use SSH port forwarding for the port given below.

~~~bash
export PYTHONPATH="$PWD/code:$PYTHONPATH"
~~~

### Find an object's ID

~~~bash
python -m foam_viewer.server -c "$RUN/config.yaml"
~~~

Open <http://127.0.0.1:8765> in your browser. You can move around the room and switch between the color view and the object-label view. Pick an object to see its ID. Use the ID from your own scene in the next commands.

### Extract, remove, or repair an object

Set `OBJECT_ID` to the ID you selected. The commands below use `14` as an example.

~~~bash
OBJECT_ID=14
python code/Vis_ext.py -c "$RUN/config.yaml" --data_path "$DATA" --object_id "$OBJECT_ID"
python code/scene_editing_anindya.py -c "$RUN/config.yaml" --data_path "$DATA" \
  --application_mode remove --target_class "$OBJECT_ID"
python code/pruning_bgd_anindya.py -c "$RUN/config.yaml" --data_path "$DATA" --object_id "$OBJECT_ID"
~~~

The first command saves a video of the object by itself in `Extract_vdo/`. The second makes a video of the scene after removal. The third saves videos of the scene after removal and after repair in the run folder. To see the two versions side by side, start the comparison viewer:

~~~bash
python -m 'Pruning_comparison_gui.foamviz_Pruning&Original_Removal' \
  -c "$RUN/config.yaml" --data_path "$DATA" --object-id "$OBJECT_ID"
~~~

Open <http://127.0.0.1:8766>.

### Place a copy of an object

Keep the run folder inside the repository. The first command saves a video of the original room and a file with the camera positions. The second command opens the editor using that file.

~~~bash
python code/scene_editing_anindya.py -c "$RUN/config.yaml" --data_path "$DATA" \
  --target_class -1 --trajectory_type 360

python -m 'insert_object_Post_pruning.foamviz_Pruning&Insert' \
  -c "$RUN/config.yaml" \
  --camera-poses "$RUN/videos_edited/scene_360/scene_360.json"
~~~

Open <http://127.0.0.1:8767> in your browser.

1. If you want to make space first, enter the ID of the object you want to take out. Click **Remove and prune** to remove it and repair the spot.
2. Click **Pointer**, then click the surface where you want to put the copy.
3. Enter the ID of the object you want to copy and click **Insert**.
4. Click **Render** to save a video of the edited room.

## Main files and folders

| Path | What it is for |
| --- | --- |
| [`code/configs/room_fixed.yaml`](code/configs/room_fixed.yaml) | Settings for training on the room data |
| [`tools/relabel_consistent.py`](tools/relabel_consistent.py) | Matches object IDs across images |
| [`code/train.py`](code/train.py), [`code/test.py`](code/test.py), [`code/eval_seg.py`](code/eval_seg.py) | Train the model and check its colors and object labels |
| [`code/Vis_ext.py`](code/Vis_ext.py), [`code/render_path.py`](code/render_path.py) | Make a video of one object or show the scene from the original camera views |
| [`code/scene_editing_anindya.py`](code/scene_editing_anindya.py), [`code/pruning_bgd_anindya.py`](code/pruning_bgd_anindya.py) | Remove objects, save camera views, and repair footprints |
| [`code/foam_viewer/`](code/foam_viewer/), [`code/Pruning_comparison_gui/`](code/Pruning_comparison_gui/), [`code/insert_object_Post_pruning/`](code/insert_object_Post_pruning/) | View the room, compare repair results, and place objects |
| [`code/output/`](code/output/) | Settings and scores from the room experiments |

## Limitations

I tested the project on one room. Moving objects, glass, and bright reflections on shiny objects can make parts of the room hard to model or label. The repair needs nearby cells to work out what the surface looked like. When a large object sits a little above the surface, some marks can stay visible after repair.

At present, the viewer places copies from the same scene. In future work, I would like to test more objects and lighting conditions, copy objects between scenes, and change their size or angle when placing them.

## References

- [Semantic Foam: Unifying Spatial and Semantic Scene Decomposition](https://openaccess.thecvf.com/content/CVPR2026/html/Sharafeldin_Semantic_Foam_Unifying_Spatial_and_Semantic_Scene_Decomposition_CVPR_2026_paper.html) · [Original code](https://github.com/AmrMSharafeldin/semanticfoam)
- [Radiant Foam: Real-Time Differentiable Ray Tracing](https://arxiv.org/abs/2502.01157)
- [SAM2: Segment Anything in Images and Videos](https://arxiv.org/abs/2408.00714)
