# **Structural hubs for diagnosis, peripheral regions for recovery: differentiable whole-brain modeling in Alzheimer's disease**  
Reproducibility code

## **Overview**  
The repository provides a complete pipeline to replicate the results presented in the paper.    

The Jupyter Notebooks are numbered and must be executed **sequentially**.

## **Installation**
First, install a `torch` version compatible with your GPU using the official documentation. We used 2.9.0+cu130. 
Then, clone this repository and install all dependencies:

```bash
git clone https://github.com/FacuRoffet99/paper-adni-diagnosis-recovery.git
pip install -r requirements.txt
```

## **System Requirements**  

- **Python**: 3.11+  
- **Hardware**:  
   - GPU access is required for the optimization process.  
   - At least 32GB of RAM is recommended.

## **Data**  

Our research uses data from two publicly available datasets:
* [Human Connectome Project (HCP)](https://www.humanconnectome.org/)
* [Alzheimer’s Disease Neuroimaging Initiative (ADNI)](https://adni.loni.usc.edu/)

In order to download them, you first must ask for permission on their respective websites.

## **Citing**  

If you use this repository in your research, please cite the original article:

- [PUBLICATION PROCESS IS ONGOING]
