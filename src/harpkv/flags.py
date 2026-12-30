import os
ARM=os.environ.get('SERVICEKV_ABLATION_ARM')
if ARM not in ['A0','A1','A2','A3','A4','A5','A6','A7']:raise ValueError('Explicit A0-A7 arm required')
FLAGS={'hbm':ARM in ['A1','A2','A3','A4','A5','A6'],
       'suffix':ARM in ['A2','A3','A4','A5','A6'],
       'dynamic':ARM in ['A3','A4','A5','A6'],
       'read_shards':(ARM in ['A4','A6','A7']) or os.environ.get('SERVICEKV_FORCE_READ_SHARDS')=='1',
       'write_cap':ARM in ['A5','A6','A7']}

ALL_GENERATED_R95=os.environ.get('SERVICEKV_ALL_GENERATED_R95')=='1'
if ALL_GENERATED_R95:
    assert ARM in ['A3','A4']
    FLAGS['hbm']=False

if os.environ.get("SERVICEKV_DISABLE_GENERATION_BUDGET")=="1":
    assert ARM=="A4"
    FLAGS["dynamic"]=False
