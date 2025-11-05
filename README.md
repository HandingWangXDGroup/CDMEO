## Morphology Evolution for Embodied Robot Design With a Classifier-Guided Diffusion Model

This repository provides the source codes of the paper:  
S. Liu, J. Yan, H. Wang and Y. Jin, "**Morphology Evolution for Embodied Robot Design With a Classifier-Guided Diffusion Model**," in IEEE Transactions on Evolutionary Computation, doi: 10.1109/TEVC.2025.3569723.  

----  
### Installation
To ensure reproducibility, please make sure evogym==1.0.0 is installed.
Unfortunately, the official EvoGym website now only provides installation instructions for version 2.0.0.
If you need to install version 1.0.0, you can download the source code by
```
git clone --recurse-submodules https://github.com/ShuleiLiu/evogym-1.0.git
```
or contact the EvoGym development team for further assistance.

----
### Running the Code

After successfully installing **evogym==1.0.0**, go to the `evogym-cdmeo/examples` directory and execute:
```
python run_cdmeo.py
```

----
### Reference
If you use this code in your research, please cite our paper:  
```bibtex
@ARTICLE{11003187,
  author={Liu, Shulei and Yan, Junchi and Wang, Handing and Jin, Yaochu},
  journal={IEEE Transactions on Evolutionary Computation}, 
  title={Morphology Evolution for Embodied Robot Design With a Classifier-Guided Diffusion Model}, 
  year={2025},
  volume={},
  number={},
  pages={1-1},
  keywords={Morphology;Robots;Optimization;Diffusion models;Aerospace electronics;Evolutionary computation;Computational modeling;Training;Soft robotics;Linear programming;Morphology design;evolutionary algorithm;diffusion model},
  doi={10.1109/TEVC.2025.3569723}
}
