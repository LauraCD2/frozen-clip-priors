import torch 
import torch.nn as nn

# data fidelity losses
def sup_loss(x, x_net, **kwargs):
    return  (x - x_net).square().mean()

def self_loss(y, x_net, physics, **kwargs):
    return (y - physics.A(x_net)).square().mean()

# regularization losses
def profe_loss(x, x_net, encoder, **kwargs):
    f_net = encoder(x_net)
    f_true = encoder(x)
    return  (f_net - f_true).square().mean()

loss_ce = nn.CrossEntropyLoss()

def classifier_loss(x, x_net, encoder, **kwargs):
    
    feats_net = encoder.get_intermediate_layers(x_net, n=1)[0]
    
    with torch.no_grad():
        feats_true =  encoder.get_intermediate_layers(x, n=1)[0]

    return - (feats_net * feats_true).mean()


def clip_loss(x_net, clip_encoder, preprocess, text_features, **kwargs):
    # normalize to unit norm
    
    positive_text, negative_text = text_features
    x_feats = clip_encoder.encode_image(preprocess(x_net))
    
    # print(text_features.shape, x_feats.shape)
    
    return  - torch.cosine_similarity(x_feats, positive_text).mean() + torch.cosine_similarity(x_feats, negative_text).mean()