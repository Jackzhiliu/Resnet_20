# module.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.resnet import ResNet, BasicBlock

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class ResNetFL(nn.Module):
    def __init__(self, num_classes, train_loader, n_systems=1):
        super().__init__()
        self.backbone = ResNet(BasicBlock, [3,3,3,0], num_classes=num_classes).to(DEVICE)
        # CIFAR stem
        self.backbone.conv1 = nn.Conv2d(3,16,3,1,1,bias=False).to(DEVICE)
        self.backbone.bn1   = nn.BatchNorm2d(16).to(DEVICE)
        self.backbone.maxpool = nn.Identity()

        self.train_loader = train_loader
        self.no_outputs   = num_classes
        self.n_systems    = n_systems

        # collect the first 2*n_systems conv layers
        convs = []
        for layer in (self.backbone.layer1,
                      self.backbone.layer2,
                      self.backbone.layer3):
            for block in layer:
                convs += [block.conv1, block.conv2]
        self.convs = convs[:2*n_systems]

        # attach one FC per conv
        self.fcs = nn.ModuleList([
            nn.Linear(
                self._out_channels_idx(idx),
                num_classes
            ).to(DEVICE)
            for idx in range(len(self.convs))
        ])

    def _out_channels_idx(self, conv_idx, ker=2, stri=2):
        """
        Flattened size = conv.out_channels × (32/ker) × (32/ker).
        Here ker=2 => H=W=16.
        """
        out_ch = self.convs[conv_idx].out_channels
        return out_ch * (32 // ker) * (32 // ker)

    def forward(self, x):
        return self.backbone(x)

    def forward_to_layer(self, x, idx):
        x = x.to(DEVICE)
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        # no maxpool

        cnt = 0
        for layer in (self.backbone.layer1,
                      self.backbone.layer2,
                      self.backbone.layer3):
            for block in layer:
                if idx == cnt:
                    return x
                x = block.conv1(x).relu()
                cnt += 1
                if idx == cnt:
                    return x
                x = block.conv2(x).relu()
                cnt += 1

        raise IndexError(f"No conv at index {idx}")

    def get_weights_index(self, idx):
        if idx >= 0:
            return self.convs[idx].weight.data.clone()
        else:
            return self.fcs[-1].weight.data.clone()

    def set_weights_index(self, w, idx):
        if idx >= 0:
            self.convs[idx].weight.data.copy_(w)
        else:
            self.fcs[-1].weight.data.copy_(w)

    def evaluate_both(self, modelnum, train_loader, val_loader):
        correct, total = 0,0
        with torch.no_grad():
            for x,y in train_loader:
                x,y = x.to(DEVICE), y.to(DEVICE)
                out = self(x)
                _,p = out.max(1)
                correct += (p==y).sum().item()
                total   += y.size(0)
        train_acc = 100*correct/total

        correct, total = 0,0
        with torch.no_grad():
            for x,y in val_loader:
                x,y = x.to(DEVICE), y.to(DEVICE)
                out = self(x)
                _,p = out.max(1)
                correct += (p==y).sum().item()
                total   += y.size(0)
        val_acc = 100*correct/total

        return [train_acc, val_acc]



# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# import torchvision.models as tvm
# import my_functional as mf
# from helper1 import gain_schedule

# DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# class MyLayer:
#     def __init__(self, name, paras, stride=1, padding=0, bias=False, activations=mf.my_identity):
#         self.name = name
#         self.param = paras
#         self.stride = stride
#         self.padding = padding
#         self.bias = bias
#         self.activations = activations
#         self.weights = None

# class Flatten(nn.Module):
#     def forward(self, x):
#         return x.view(x.size(0), -1)

# class MyCNN(nn.Module):
#     def __init__(self, n_classes):
#         super(MyCNN, self).__init__()
#         self.layers = []
#         self.n_classes = n_classes

#     def add(self, layer: MyLayer):
#         if layer.name == 'conv':
#             layer.weights = nn.Conv2d(*layer.param,
#                                        stride=layer.stride,
#                                        padding=layer.padding,
#                                        bias=layer.bias).to(DEVICE)
#         elif layer.name == 'pool':
#             layer.weights = nn.MaxPool2d(*layer.param)
#         elif layer.name == 'flat':
#             layer.weights = Flatten()
#         elif layer.name == 'adavg':
#             layer.weights = nn.AdaptiveAvgPool2d(*layer.param)
#         elif layer.name == 'fc':
#             layer.weights = nn.Linear(*layer.param, bias=layer.bias).to(DEVICE)
#         elif layer.name == 'bn':
#             layer.weights = nn.BatchNorm1d(*layer.param).to(DEVICE)
#         elif layer.name == 'dp':
#             layer.weights = nn.Dropout(p=layer.param).to(DEVICE)
#         elif layer.name == 'identity':
#             layer.weights = None
#         self.layers.append((layer.name, layer.weights, layer.activations))

#     def forward(self, x):
#         for name, module, act in self.layers:
#             if name in ['conv', 'fc']:
#                 x = act(module(x))
#             elif name in ['pool', 'flat', 'adavg', 'bn', 'dp']:
#                 x = module(x)
#             else:
#                 x = x
#         return x

#     def forward_to_layer(self, x, to_layer):
#         for name, module, act in self.layers[:to_layer]:
#             if name in ['conv', 'fc']:
#                 x = act(module(x))
#             else:
#                 x = module(x)
#         return x

#     def get_weights_index(self, idx):
#         """Return a clone of the weight tensor for layer index idx."""
#         name, module, _ = self.layers[idx]
#         return module.weight.data.clone()

#     def set_weights_index(self, w, idx):
#         name, module, _ = self.layers[idx]
#         module.weight.data = w.to(DEVICE)

# # -----------------------------------------------------------------------------
# # ResNet-20 backbone factory
# # -----------------------------------------------------------------------------

# def _build_resnet20(num_blocks, num_classes):
#     # instantiate the full CIFAR ResNet-20
#     full = tvm.resnet.ResNet(
#         block=tvm.resnet.BasicBlock,
#         layers=[3,3,3],
#         num_classes=num_classes
#     ).to(DEVICE)

#     # flatten all BasicBlocks
#     blocks = []
#     for stage in (full.layer1, full.layer2, full.layer3):
#         blocks.extend(list(stage))

#     # keep only the first num_blocks
#     kept = blocks[:num_blocks]

#     # repack into 3 stages of up to 3 blocks each
#     def repack(lst, count):
#         seq = lst[:count]
#         del lst[:count]
#         return nn.Sequential(*seq)

#     buf = kept.copy()
#     full.layer1 = repack(buf, 3)
#     full.layer2 = repack(buf, 3)
#     full.layer3 = repack(buf, 3)

#     return full

# # expose r0…r9
# # r0: minimal conv+classifier
# # r1–r9: first 1…9 BasicBlocks of ResNet-20
# globals()['r0'] = lambda num_classes, loader: MyCNN(num_classes).add(MyLayer('conv', [3,16,3],1,1,False,F.relu)) or None
# for i in range(1, 10):
#     globals()[f'r{i}'] = lambda num_classes, loader, cnt=i: _build_resnet20(cnt, num_classes)
