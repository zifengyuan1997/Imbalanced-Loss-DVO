# Imbalanced-Loss-DVO
Imbalanced Loss for Deep Visual Odometry

Zifeng Yuan, Yuyao Shen, Yiming Liu, and Yongqing Wang. Motion Imbalanced Learning of Deep Visual Odometry for Urban Driving. Submitted to IEEE Transactions on Intelligent Transportation Systems. 

The project is exploited based on [DeepVO](https://github.com/ChiWeiHsiao/DeepVO-pytorch) and [MSST-VO](https://github.com/zifengyuan1997/MSST-VO-Code). 

The code is successfully tested in the PyTorch environment with the following packages: 
- PyTorch 2.6.0
- Torchvision 0.21.0
- Python 3.12.9
- Numpy 2.2.2

Add the following codes in ```main.py``` to create ```len_df.npy``` to store the number of samples in training and testing sets:
```python
len_df = (len(train_df.index), len(valid_df.index))
np.save('len_df.npy', len_df)
```
and add the learning parameters of loss function in the optimizer: 
```python
optimizer = torch.optim.Adagrad(list(M_deepvo.parameters())+list(criterion.parameters()), lr=0.0001, eps=1e-8)
```


