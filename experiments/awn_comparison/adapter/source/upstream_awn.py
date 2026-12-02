"""Load original upstream MLP definitions without importing optional graph/vision engines.
The upstream sources must be supplied locally at the pinned commit.
"""
import ast
import importlib
import types
from pathlib import Path
import torch
from layout import ROOT

class Interface(torch.nn.Module):
    def __init__(self, dim_input_features, dim_target, config):
        super().__init__()
        self.dim_input_features=dim_input_features
        self.dim_target=dim_target
        self.config=config

def initialize(seed):
    upstream=ROOT/"reference/awn"
    space=dict(ModelInterface=Interface, Metric=object, Optimizer=object, Batch=torch.Tensor)
    registry={}
    def resolve(name):
        module, attr=name.rsplit(".",1)
        if name in registry: return registry[name]
        return getattr(importlib.import_module(module),attr)
    def config_class(config, key):
        val=config.get(key)
        if val is None: return None,{}
        if isinstance(val,str): return resolve(val),{}
        return resolve(val["class_name"]), val.get("args",{})
    space.update(s2c=resolve,return_class_and_args=config_class)
    for module,names in [
        ("distribution",{"inv_softplus","ContinuousDistribution","Exponential","DiscretizedDistribution","TruncatedDistribution"}),
        ("dynamic_optimizers",None),
        ("dynamic_architecture",{"DynamicArchitecture","DynamicMLP","ElementwiseProductWithScaledGrad"}),
        ("model",{"AWN"}),("metric",{"ELBO_Classification"})]:
        path=upstream/(module+".py")
        tree=ast.parse(path.read_bytes(),filename=str(path))
        tree.body=[n for n in tree.body if (isinstance(n,(ast.ClassDef,ast.FunctionDef)) and (names is None or n.name in names))
                   or (isinstance(n,ast.Import) and all(x.name in ("torch","time","math","numpy") for x in n.names))
                   or (isinstance(n,ast.ImportFrom) and (n.module.split(".")[0] in ("typing","torch","collections")))]
        exec(compile(tree,str(path),"exec"),space)
        registry.update({module+"."+n.name:space[n.name] for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))})
    config=dict(num_hidden_layers=3,n_observations=2048,quantile=.9,theta_prior_scale=1.,alpha_prior_mean=.01,
                alpha_prior_scale=.01,activation="torch.nn.functional.relu6",activation_outer=None,init_type="gaussian",
                dynamic_architecture="dynamic_architecture.DynamicMLP",truncated_distribution=dict(class_name="distribution.TruncatedDistribution",
                args=dict(discretized_distribution=dict(class_name="distribution.DiscretizedDistribution",
                args=dict(base_distribution=dict(class_name="distribution.Exponential",args=dict(rate=.01,boundary=.0005)))))))
    torch.manual_seed(seed)
    model=space["AWN"](2,2,config)
    model.to("cpu")
    opt=torch.optim.Adam(model.parameters(),lr=.01)
    model.set_optimizer(types.SimpleNamespace(optimizer=opt))
    return model,opt,space["ELBO_Classification"](),config
