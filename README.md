## Paper
**Language-only Efficient Training of Zero-shot Composed Image Retrieval**</br>
Link: https://arxiv.org/pdf/2312.01998

## Running the code 
The code we used to replicate this project is in the CSE_586_project_lincir.ipynb file. This code was run on Google Colab. The image datasets were manually downloaded and uploaded on drive, so anyone running this code will have to make required data path changes. 

## Required dependencies
Run these commands to install all the required dependencies 
```bash
pip install -q transformers diffusers accelerate datasets spacy clip-retrieval
python -m spacy download en_core_web_sm
```

## Training LiNCIR
LinCIR can be trained by running this cell of code

```bash
!python -m torch.distributed.run --nproc_per_node 1 --nnodes 1 --node_rank 0 \
  --master_addr localhost --master_port 5100 train_phi.py \
  --batch_size 512 \
  --output_dir "$ckpt_path" \
  --cirr_dataset_path "$cirr_path" \
  --mixed_precision fp16 \
  --clip_model_name large \
  --validation_steps 1000 \
  --checkpointing_steps 1000 \
  --seed 12345 \
  --lr_scheduler constant_with_warmup --lr_warmup_steps 0 \
  --num_workers 2 \
  --max_train_steps 20000
```
If you have a powerful GPU machine with 8 GPUs, simply run the above script. For less powerful GPU machine with single GPU, set `--nuproc_per_node` to 1 and adjust `--batch_size` to 256 or 512. Rest assured, the results will be consistent.

If you'd like to use ViT-Large, Huge or Giga as CLIP backbone, change `--clip_model_name` to large, huge, or giga each. To use ViT-Huge and Giga, one needw a really powerful GPU.

## Evaluating LinCIR
Here, we have evaluated LinCIR on FashionIQ, and to evaluate, run the following command 

```bash
$ python validate.py \
--eval-type phi \
--dataset fashioniq \
--dataset-path /path/to/fashioniq \
--phi-checkpoint-name /path/to/trained_your/phi_best.pt \
--clip_model_name large
```

## What each file does
1) data_utils.py: Handles loading images and text, and helps in preparing batches of data for the model
2) models.py: Defines the model architecure
3) encode_with_pseudo_tokens.py: Used for precomputing and saving the CLIP text embeddings for the text only training data so the main training script can run much faster by loading these  vectors instead of processing the raw text every time
4) generate_test_submission: Creates submission file for CIRR dataset which can be used for evaluation
5) loader.py: Has different classes for different datasets like CIRR and FashionIQ
6) demo.py: Used to demo this model on a dataset
7) train_phi.py: Main training script for the projection module
8) validate.py: Helps in testing as it runs the evaluation loop on datasets to check how well the model performs
9) CSE_586_project_lincir.ipynb: Jupyter notebook we used to replicate this model
