
# Super-resolution with Deep Image Prior, SIREN and SwinIR

COMSM0160 Advanced Visual AI coursework. x8 and x16 bicubic SR on DIV2K,
with additive Gaussian noise, comparing two single-image priors with a learned one.

## Results (24 test images, 512x512 crops, mean PSNR in dB)

| Method           | x8 clean  | x8 sigma=5 | x8 sigma=15 | x8 sigma=30 | x16 clean |
|------------------|-----------|------------|-------------|-------------|-----------|
| Bicubic          | 23.00     | 22.74      | 21.24       | 18.58       | 20.74     |
| Deep Image Prior | 22.50     | 22.48      | 22.25       | 20.74       | 21.09     |
| SIREN            | 22.73     | 22.64      | 22.00       | 20.15       | 21.29     |
| SwinIR           | **24.80** | 23.24      | 18.86       | 14.53       | **22.10** |
| SwinIR-FT        | 24.72     | **24.07**  | **22.96**   | **21.80**   | 22.09     |

Best value is in bold. Test images are DIV2K validation from 0801-0824 (listed in 'test_ids.txt'). Settings were chosen
on separate tuning images (0897-0900). 700 iterations for DIP, omega_0 = 30 and 100 iterations for
the SIREN.
SwinIR uses the authors' pre-trained weights. SwinIR-FT is the same x8 model fine-tuned for 8,000 iterations on the first 400 DIV2K training images with Gaussian noise augmentation (sigma drawn from 0 to 35).
PSNR, SSIM and LPIPS for every image are in `results/<method>/metrics.csv`.
Fine-tuned weights and output images are not stored here due to their size and the notebooks recreate them.


### Extra experiments

- `results/full_validation_x8.csv` = Bicubic and SwinIR on all the 100 validation images
  to check that crops were representative.
- `results/dip_channels_check.csv` = DIP with 64 against 128 channels on two tuning images.
- `results/cost.csv` = parameters, time and peak GPU memory per method.
- `results/finetune/log.csv` = loss and validation PSNR during fine tuning.
- `results/inr_naive` = Ablation, the SIREN fitted directly to the LR pixel.
- ` results/dip_2000`, `results/inr_1000` = the same methods without early stopping. (dip_2000 holds some extra rows for later images.) 

## How to run
Open the notebooks in Google Colab with a T4 GPU and run in order. Every notebook
starts with the same cell, which mounts Google Drive and clones the two external repositories.
Results are saved after every image, so an interrupted run resumes where it stopped.

## Layout
```
code/cw_utils.py        data, degradations, metrics, experiment runner
code/method_inr.py      SIREN super-resolution (degradation-aware and naive)
code/method_dip.py      Deep Image Prior super-resolution
code/method_swinir.py   SwinIR wrapper (x8, and x16 as x2 then x8)
code/analysis.py        tables and figures
code/train_swinir.py    SwinIR fine-tuning 
results/                metrics.csv per method, tuning curves , extra experiments
figures/                every figure in the report
notebooks/              all notebooks used in training , in run order (there is no 07 or 10)
test_ids.txt            the 24 test image ids
requirements.txt        Python packages               
```

## Credits
- DIP network: course lab repository UoB-CS-AVAI/Week2-train-Deep-Neural-Network-to-denoise-image,
  based on Ulyanov et al., "Deep Image Prior", CVPR 2018.
- SIREN layer and initialisation: based on Sitzmann et al., "Implicit Neural
  Representations with Periodic Activation Functions", NeurIPS 2020.
- SwinIR code and pre-trained weights: https://github.com/JingyunLiang/SwinIR (Liang et al., ICCV
  Workshops 2021). The weights were downloaded by the notebook and not stored here.
- DIV2K: Agustsson and Timofte, CVPR Workshops 2017. The data are downloaded, not stored here.

## AI use
An AI assistant (Gemini in google colab) was used throughout this coursework to debug and create the skeleton in 'code/' and notebook cells and extend experimental designs. I ran every experiment myself, selected the hyper-parameters from my own tuning runs and verified every reported number against the saved result files. 
