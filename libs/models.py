import torch.nn as nn
import torch

import clip

from .CLIPDenoising_arch import CLIPDenoising

class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(64 * 28 * 28, 128)
        self.relu3 = nn.ReLU()
        self.fc2 = nn.Linear(128, 10)
        self.softmax = nn.LogSoftmax(dim=1)

    def forward(self, x):
        x = self.relu1(self.conv1(x))
        x = self.relu2(self.conv2(x))
        x = self.flatten(x)
        x = self.relu3(self.fc1(x))
        x = self.fc2(x)
        x = self.softmax(x)
        return x

class ClipRN50MultiscaleEncoder(torch.nn.Module):
    def __init__(self, clip_model):
        super(ClipRN50MultiscaleEncoder, self).__init__()
        
        self.visual = clip_model.visual
        self.layer1 = self.visual.layer1
        self.layer2 = self.visual.layer2
        self.layer3 = self.visual.layer3
        self.layer4 = self.visual.layer4
        
    
    def stem(self, x):
        x = self.visual.relu1(self.visual.bn1(self.visual.conv1(x)))
        x = self.visual.relu2(self.visual.bn2(self.visual.conv2(x)))
        x = self.visual.relu3(self.visual.bn3(self.visual.conv3(x)))
        x = self.visual.avgpool(x)
        return x

    def forward(self, x):
        
        features = {}
        
        x = x.type(self.visual.conv1.weight.dtype)
        
        x = self.stem(x)
        features['F1'] = x  # spatial dims: H/4, W/4
        x = self.layer1(x)
        features['F2'] = x  # spatial dims: H/8, W/8
        x = self.layer2(x)
        features['F3'] = x  # spatial dims: H/16, W/16
        x = self.layer3(x)
        features['F4'] = x  # spatial dims: H/32, W/32
        return features
    

class ClipRN50MultiscaleDecoder(torch.nn.Module):
    def __init__(self, feats=[1024, 512, 256, 64], output_channels=3):
        super(ClipRN50MultiscaleDecoder, self).__init__()
        
        base_feats = 64
        
        # inverse layers from multiscale features to image
        self.invlayer3 = torch.nn.Sequential(
            torch.nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            torch.nn.Conv2d(feats[0], base_feats, kernel_size=1, padding=0),
            torch.nn.Conv2d(base_feats, base_feats, kernel_size=3, padding=1),
            torch.nn.ReLU(), 
            torch.nn.Conv2d(base_feats, feats[1], kernel_size=1, padding=0),
            torch.nn.ReLU(), 
        )
        
        self.invlayer2 = torch.nn.Sequential(
            torch.nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            torch.nn.Conv2d(feats[1], base_feats, kernel_size=1, padding=0),
            torch.nn.Conv2d(base_feats, base_feats, kernel_size=3, padding=1),
            torch.nn.ReLU(), 
            torch.nn.Conv2d(base_feats, feats[2], kernel_size=1, padding=0),
            torch.nn.ReLU(), 
        )
        
        self.invlayer1 = torch.nn.Sequential(
            torch.nn.Conv2d(feats[2], base_feats, kernel_size=1, padding=0),
            torch.nn.Conv2d(base_feats, base_feats, kernel_size=3, padding=1),
            torch.nn.ReLU(), 
            torch.nn.Conv2d(base_feats, feats[3], kernel_size=1, padding=0),
            torch.nn.ReLU(),
        )
        
        self.lastlayer = torch.nn.Sequential(
            torch.nn.Upsample(scale_factor=4, mode='bilinear', align_corners=False),
            torch.nn.Conv2d(feats[3], base_feats, kernel_size=1, padding=0),
            torch.nn.Conv2d(base_feats, base_feats, kernel_size=3, padding=1),
            torch.nn.ReLU(), 
            torch.nn.Conv2d(base_feats, feats[3], kernel_size=1, padding=0),
            torch.nn.ReLU(),
            # torch.nn.Conv2d(feats[3], output_channels, kernel_size=3, padding=1),           
        )
        
    def forward(self, features):
        
        
        x = features['F4']
        x = self.invlayer3(x)
        x = x + features['F3']
        x = self.invlayer2(x)
        x = x + features['F2']
        x = self.invlayer1(x)
        x = x + features['F1']
                
        x = self.lastlayer(x)
        
        return x
        
        
class CLIPDenoiser(torch.nn.Module):
        def __init__(self, 
                     clip_model="RN50", 
                     algo_style="RED", 
                     device='cpu',
                     in_channels=3):
            super(CLIPDenoiser, self).__init__()
            
            out_feats = 64
            
            encoder, _ = clip.load(clip_model, device='cpu')
            
            self.mult_encoder = ClipRN50MultiscaleEncoder(encoder)
            self.freeze_encoder()
            
            self.mult_decoder = ClipRN50MultiscaleDecoder()
            # self.mult_decoder = ClipDRunetMultiscaleDecoder(output_channels=out_feats)
        
            self.algo_style = algo_style
            
            # self.last_conv = torch.nn.Conv2d(in_channels=3+64,
            #                                out_channels=3,
            #                                kernel_size=3,
            #                                padding=1)
            
            if  in_channels !=3:
                # adapt input channels to 3 channels of CLIP
                self.adapter = torch.nn.Conv2d(in_channels, 3,
                                               kernel_size=1, padding=0)
                
            else:
                self.adapter = torch.nn.Identity()
                #self.adapter = torch.nn.Sequential(
                #    torch.nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
                #    torch.nn.ReLU(),
                #    torch.nn.Conv2d(32, 3, kernel_size=3, padding=1),
                #)
            
            self.cnn = torch.nn.Sequential(
                torch.nn.Conv2d(3+out_feats, 32, kernel_size=3, padding=1),
                torch.nn.ReLU(),
                torch.nn.Conv2d(32, 32, kernel_size=3, padding=1),
                torch.nn.ReLU(),
                torch.nn.Conv2d(32, in_channels, kernel_size=3, padding=1),
            )
            
        def forward(self, x, sigma=None):

            x_adapted = self.adapter(x)
            mult_feats = self.mult_encoder(x_adapted)
            out_feats  = self.mult_decoder(mult_feats)
            
            x_out = torch.cat((x_adapted, out_feats), dim=1)
            x_recon = self.cnn(x_out)
            
            return self.output_type(x, x_recon)
        
        def output_type(self, x, x_est):
            
            if self.algo_style == "RED":
                return x - x_est
            elif self.algo_style == "PnP":
                return x_est
            else:
                raise ValueError("algo_style must be 'RED' or 'PnP'")
            
        def freeze_encoder(self):
            
            for param in self.mult_encoder.parameters():
                param.requires_grad = False
                

class CLIPAnyUp(torch.nn.Module):
    def __init__(self, 
                 clip_model="RN50", 
                 device='cpu',
                 in_channels=3):
        super(CLIPAnyUp, self).__init__()
        
        encoder, _ = clip.load(clip_model, device=device)
        
        self.mult_encoder = ClipRN50MultiscaleEncoder(encoder)
        self.freeze_encoder()


        self.anyup = torch.hub.load('wimmerth/anyup', 'anyup')
        self.freeze_anyup()
        
        base_feats = 64
        feats = [1024, 512, 256, 64]
            
        
        self.adapter = torch.nn.Identity()
        
        self.processor = torch.nn.Sequential(
            torch.nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            torch.nn.ReLU(),
            torch.nn.Conv2d(32, 32, kernel_size=3, padding=1),
            torch.nn.ReLU(),
            torch.nn.Conv2d(32, in_channels, kernel_size=1, padding=0),
        )
        
        
        self.conv_block1 = torch.nn.Sequential(
            torch.nn.Conv2d(feats[0] + 3, base_feats, kernel_size=1, padding=0),
            torch.nn.Conv2d(base_feats, base_feats, kernel_size=3, padding=1),
            torch.nn.ReLU(),
        )
        
        self.conv_block2 = torch.nn.Sequential(
           torch.nn.Conv2d(feats[1] + base_feats, base_feats, kernel_size=1, padding=0),
           torch.nn.Conv2d(base_feats, base_feats, kernel_size=3, padding=1),
           torch.nn.ReLU(),
        )
        
        self.last_layer = torch.nn.Sequential(
            torch.nn.Conv2d(base_feats, in_channels, kernel_size=1, padding=0),
        #     torch.nn.ReLU(),
        )
        
        
    def forward(self, x, sigma=None):


        x_adapted = self.adapter(x)
        x_adapted = self.processor(x_adapted) 
        
        mult_feats = self.mult_encoder(x_adapted)
        
        f3 = mult_feats['F3']
        f4 = mult_feats['F4']
        
        f3 = self.anyup(x_adapted, f3)
        f4 = self.anyup(x_adapted, f4)
        
        inpt1 = torch.cat((f4, x_adapted), dim=1)
        z = self.conv_block1(inpt1)
        
        inpt2 = torch.cat((f3, z), dim=1)
        z = self.conv_block2(inpt2)      
        
        return self.last_layer(z) + x_adapted
        
    def freeze_encoder(self):
        
        for param in self.mult_encoder.parameters():
            param.requires_grad = False
        
    def freeze_anyup(self):
        
        for param in self.anyup.parameters():
            param.requires_grad = False
            
class ClipDRunetMultiscaleDecoder(torch.nn.Module):
    def __init__(self, 
                 nc=(64, 256, 512, 1024), 
                 nb=1, 
                 act_mode='R',
                 upsample_mode='convtranspose',
                 output_channels=64):
        super(ClipDRunetMultiscaleDecoder, self).__init__()
        
        # Helper function para crear bloques residuales
        def make_resblock(in_ch, out_ch, n_blocks):
            blocks = []
            for _ in range(n_blocks):
                blocks.append(
                    nn.Sequential(
                        nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1, bias=False),
                        nn.ReLU(inplace=True) if act_mode == 'R' else nn.LeakyReLU(0.2, inplace=True),
                        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
                    )
                )
            return nn.Sequential(*blocks)
        
        # Helper function para upsampling
        def make_upsample(in_ch, out_ch, mode):
            if mode == 'convtranspose':
                return nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2, padding=0, bias=False)
            elif mode == 'upconv':
                return nn.Sequential(
                    nn.Upsample(scale_factor=2, mode='nearest'),
                    nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
                )
            elif mode == 'pixelshuffle':
                return nn.Sequential(
                    nn.Conv2d(in_ch, out_ch * 4, kernel_size=3, stride=1, padding=1, bias=False),
                    nn.PixelShuffle(upscale_factor=2)
                )
            else:
                raise NotImplementedError(f"Upsample mode {mode} not implemented")
        
        # Body: procesa F4 (features más profundas)
        self.m_body = nn.Sequential(*[
            self._make_res_block(nc[3], nc[3], act_mode) for _ in range(nb)
        ])
        
        # Upsampling layers (invertir el orden de las features)
        # F4 -> F3
        self.m_up3 = nn.Sequential(
            make_upsample(nc[3], nc[2], upsample_mode),
            *[self._make_res_block(nc[2], nc[2], act_mode) for _ in range(nb)]
        )
        
        # F3 -> F2
        self.m_up2 = nn.Sequential(
            make_upsample(nc[2], nc[1], upsample_mode),
            *[self._make_res_block(nc[1], nc[1], act_mode) for _ in range(nb)]
        )
        
        # F2 -> F1
        self.m_up1 = nn.Sequential(
            make_upsample(nc[1], nc[0], upsample_mode),
            *[self._make_res_block(nc[0], nc[0], act_mode) for _ in range(nb)]
        )
        
        print("last feats:", nc[0])
        # Capa final
        self.m_tail = nn.Conv2d(nc[0], output_channels, kernel_size=3, padding=1, bias=False)
        
    def _make_res_block(self, in_channels, out_channels, act_mode):
        """Crea un bloque residual similar a DRUNet"""
        if act_mode == 'R':
            activation = nn.ReLU(inplace=True)
        elif act_mode == 'L':
            activation = nn.LeakyReLU(0.2, inplace=True)
        elif act_mode == 'E':
            activation = nn.ELU(inplace=False)
        else:
            activation = nn.ReLU(inplace=True)
            
        return ResBlock_DRUNet(in_channels, out_channels, activation)
    
    def forward(self, features):
        """
        Args:
            features: dict con keys 'F1', 'F2', 'F3', 'F4'
                F1: [B, 64, H/4, W/4]
                F2: [B, 256, H/8, W/8]  
                F3: [B, 512, H/16, W/16]
                F4: [B, 1024, H/32, W/32]
        """
        # Procesar features más profundas
        x = self.m_body(features['F4'])
        
        
        # Upsampling con conexiones residuales (skip connections)
        x = self.m_up3(x) + features['F3']
        x = self.m_up2(x) + features['F2']
        x = self.m_up1(x) + features['F1']
        
        # Capa final
        x = self.m_tail(x)
        
        return x


class ResBlock_DRUNet(nn.Module):
    """Bloque residual estilo DRUNet: x + conv(activation(conv(x)))"""
    def __init__(self, in_channels, out_channels, activation):
        super(ResBlock_DRUNet, self).__init__()
        self.conv0 = nn.Conv2d(in_channels, 32, kernel_size=1, padding=0, bias=False)
        self.conv1 = nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False)
        self.activation = activation
        self.conv2 = nn.Conv2d(32, out_channels, kernel_size=3, padding=1, bias=False)
        
    def forward(self, x):
        residual = x
        out = self.conv0(x)
        out = self.conv1(out)
        out = self.activation(out)
        out = self.conv2(out)

        return out + residual
    
    
    
def build_clip_denoiser(device, clip_model_name, aug_level, clip_weights=False):
    """Instantiate CLIPDenoising with pretrained CLIP weights."""
    
    if clip_weights:
        clip_weights = clip.load(clip_model_name, device=device)[0]
        # save weights temporarily
        temp_path = "./tmp/temp_clip_weights.pth"
        torch.save(clip_weights.state_dict(), temp_path)
        clip_weights = temp_path  
    else:
        clip_weights = None  
    
    backbone = CLIPDenoising(
        num_blocks=[3, 4, 6, 3],
        inp_channels=3,
        out_channels=3,
        depth=5,
        wf=64,
        slope=0.2,
        model_path=clip_weights,
        aug_level=aug_level,
    )
    return backbone.to(device).float()