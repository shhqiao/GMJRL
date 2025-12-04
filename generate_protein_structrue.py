import torch
import esm
import numpy as np
import pandas as pd
import os

model = esm.pretrained.esmfold_v1()
model = model.eval().cuda()

datasets = ["BindingDB", "davis", "KIBA", "DrugBank"]

for dataset in datasets:
    fastas = list(pd.read_excel("Data/" + dataset + "/targets.xlsx")['protein_fastas'])
    id = list(pd.read_excel("Data/" + dataset + "/targets.xlsx")['Protein_Name'])
    for i in range(len(fastas)):
        seq_to_write = fastas[i]
        out_file = "protein_structrue/" + dataset + "/structure/" + id[i] + ".pdb"
        if not os.path.exists(out_file):
            with torch.no_grad():
                output = model.infer_pdb(seq_to_write)
            output_folder = "protein_structrue/" + dataset + "/structure/"
            os.makedirs(output_folder, exist_ok=True)
            with open(out_file, "w") as f:
                f.write(output)
            print(out_file)



