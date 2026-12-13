# new_algorithm — our own, mathematically grounded flower detector/counter

Goal (Dec 2026 meeting): understand the mathematics inside YOLO through its history, find the parts that are
weak or only heuristic, and build OUR OWN compatible algorithm. YOLO (white + pink, scripts 44-46) stays as the
baseline to compare with, under the same fair protocol and the same marked tiles.

STATUS (13 Dec 2026): papers read and summarised; the main direction has changed (see notes/02_research_direction.md).
Start here:
- notes/01_how_the_papers_work.md   how every paper works, equations, admitted weaknesses, what it means for us
- notes/02_research_direction.md    the proposed contribution (multi-view capture-recapture on top of YOLO) + what to prove + steps
- papers/DOWNLOAD_LINKS.md          links for every paper (all checked to exist) - save the PDFs into papers/
- code/01_spacing_check.py -> results/spacing_check.txt   our flowers are far apart; NMS is not what loses them

Folders
- papers/   the PDFs (downloaded by Ahmed; links in papers/DOWNLOAD_LINKS.md)
- notes/    one short note per paper: the model, the loss, what changed from the version before, what is weak
- code/     the new algorithm (simple procedural Python, like the rest of the project)
- results/  its outputs and scores

## Reading list (download into papers/)
Core history (the "handful" of papers):
1. Redmon, Divvala, Girshick, Farhadi (2016) You Only Look Once: Unified, Real-Time Object Detection. CVPR. arXiv 1506.02640
2. Redmon, Farhadi (2017) YOLO9000: Better, Faster, Stronger. CVPR. arXiv 1612.08242
3. Redmon, Farhadi (2018) YOLOv3: An Incremental Improvement. arXiv 1804.02767
4. Bochkovskiy, Wang, Liao (2020) YOLOv4: Optimal Speed and Accuracy of Object Detection. arXiv 2004.10934
5. Terven, Cordova-Esparza, Romero-Gonzalez (2023) A Comprehensive Review of YOLO Architectures in Computer Vision:
   From YOLOv1 to YOLOv8 and YOLO-NAS. Machine Learning and Knowledge Extraction 5(4). arXiv 2304.00501

The pieces inside YOLOv8 (the version we use; it has no paper of its own):
6. Ge et al. (2021) YOLOX: Exceeding YOLO Series in 2021 (anchor-free, decoupled head). arXiv 2107.08430
7. Zheng et al. (2020) Distance-IoU Loss (DIoU / CIoU box loss). AAAI. arXiv 1911.08287
8. Li et al. (2020) Generalized Focal Loss (Distribution Focal Loss, DFL). NeurIPS. arXiv 2006.04388
9. Feng et al. (2021) TOOD: Task-aligned One-stage Object Detection (the label assigner). ICCV. arXiv 2108.07755

Background the YOLO papers build on:
10. Lin et al. (2017) Feature Pyramid Networks for Object Detection. CVPR. arXiv 1612.03144
11. Lin et al. (2017) Focal Loss for Dense Object Detection. ICCV. arXiv 1708.02002

Point-based alternatives (our marks are POINTS, flowers have nearly fixed size):
12. Zhou, Wang, Krahenbuhl (2019) Objects as Points (CenterNet). arXiv 1904.07850
13. Song et al. (2021) Rethinking Counting and Localization in Crowds: A Purely Point-Based Framework (P2PNet). ICCV. arXiv 2107.12746
14. Lempitsky, Zisserman (2010) Learning to Count Objects in Images. NeurIPS (proceedings site; not on arXiv)

## Plan
1. Read 1-5, then 6-9. Note for each: the model output, the loss (write the equation), the label assignment,
   the post-processing (NMS), and what the authors say does not work well.
2. Write the YOLO mathematics in our own notation (grid, objectness, class probability, box, loss, NMS).
3. Find the parts that are heuristic or weak for OUR problem (small ~21 px flowers, touching flowers, point marks).
4. Build our algorithm (see notes/ideas.md), compare with YOLO2 on the same tiles, same matching.
