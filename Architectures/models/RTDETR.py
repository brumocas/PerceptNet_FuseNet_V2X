import ultralytics
import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics import RTDETR


class rtdetr(nn.Module):
    def __init__(self, name, nc=80, nd=100, nq=300, predict=False):
        super().__init__()
        self.name = name
        self.nc = nc
        self.nd = nd
        self.nq = nq
        self.predict = predict

        assert self.name in ["rtdetr-l.pt", "rtdetr-x.pt", "rtdetr-l.yaml", "rtdetr-x.yaml", "rtdetr-resnet50.yaml", "rtdetr-resnet101.yaml"], "Select a valid pretrained model or configuration file."
        self.original_model = RTDETR(self.name) # load the model - pretrained *.pt models as well as configuration *.yaml files can be passed

        # split original model into backbone and head
        self.rtdetr_backbone = self.original_model.model.model[:-1]        
        self.rtdetr_head = self.original_model.model.model[-1]

        # adapt to the classes in the dataset
        #self.rtdetr_backbone[0].stem1.conv = nn.Conv2d(2, 32, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1), bias=False) # adjust input size
        self.rtdetr_head.nc = self.nc
        self.rtdetr_head.num_denoising = self.nd
        self.rtdetr_head.num_queries = self.nq # default number of queries is 300
        self.rtdetr_head.denoising_class_embed = nn.Embedding(self.nc, 256)
        self.rtdetr_head.enc_score_head = nn.Linear(256, self.nc, bias=True)
        self.rtdetr_head.dec_score_head = nn.ModuleList([nn.Linear(256, self.nc, bias=True) for _ in range(6)])

    def forward(self, x, batch=None):
        y = []
        # RT-DETR Backbone forward pass
        for b in self.rtdetr_backbone: # m_.i, m_.f, m_.type = i, f, t  # attach index, 'from' index, type
            if b.f != -1:  # if not from previous layer
                x = y[b.f] if isinstance(b.f, int) else [x if j == -1 else y[j] for j in b.f] # from earlier layers
            x = b(x)  # run
            y.append(x if b.i in self.original_model.model.save else None)

            # RT-DETR Head forward pass
            x = self.rtdetr_head([y[j] for j in self.rtdetr_head.f], batch) # as originally implemented, with 3 feature maps

            if self.predict:
                bboxes, scores = x[0].split((4, x[0].size(-1) - 4), dim=-1)
                return bboxes, scores

            else:
                dec_bboxes, dec_scores, enc_bboxes, enc_scores, dn_meta = x if self.rtdetr_head.training else x[1]

                if dn_meta is None:
                    dn_bboxes, dn_scores = None, None
                else:
                    dn_bboxes, dec_bboxes = torch.split(dec_bboxes, dn_meta["dn_num_split"], dim=2)
                    dn_scores, dec_scores = torch.split(dec_scores, dn_meta["dn_num_split"], dim=2)  

                dec_bboxes = torch.cat([enc_bboxes.unsqueeze(0), dec_bboxes]) # (7, bs, 300, 4)
                dec_scores = torch.cat([enc_scores.unsqueeze(0), dec_scores]) # (7, bs, 300, nc)
                
                return dec_bboxes, dec_scores, dn_bboxes, dn_scores, dn_meta
            

    def set_trainable(self, freezebn=False):
        self.rtdetr_backbone.train()
        for module in self.rtdetr_backbone.modules():
            if isinstance(module, nn.BatchNorm2d):
                for param in module.parameters():
                    param.requires_grad = not freezebn
            else:
                for param in module.parameters():
                    param.requires_grad = True

        self.rtdetr_head.train()
        for module in self.rtdetr_head.modules():
            if isinstance(module, nn.BatchNorm2d):
                for param in module.parameters():
                    param.requires_grad = not freezebn
            else:
                for param in module.parameters():
                    param.requires_grad = True


    def set_eval(self):
        self.rtdetr_backbone.eval()
        for param in self.rtdetr_backbone.parameters():
            param.requires_grad = False

        self.rtdetr_head.eval()
        for param in self.rtdetr_head.parameters():
            param.requires_grad = False

# usage example:
# rtdetr_model = rtdetr(RTDETR_PT_MODEL, nc=NCLASSES, nd=ND, predict=False).to(device)