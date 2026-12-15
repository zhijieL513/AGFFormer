import os
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import StepLR
import torch.optim as optim
import torch.nn as nn
from dataset import *
from losses_and_metrics_for_mesh import *
import pandas as pd
import torch.nn.functional as F
import random
 

import torch
from torch.utils.data import DataLoader
  
from model import AGFFormer_seg
    
import os
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID" 
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
 


import datetime

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

if __name__ == '__main__':
    # setup_seed(1111)
    start_time = datetime.datetime.now()

    
    ncells = 10000 
    
    train_list_path = './Teeth3DS/train_list_10000.csv'
    test_list_path = './Teeth3DS/test_list_10000.csv'
    
    labels_dir = './Teeth3DS/tooth_label'

    model_path = './checkpoint/AGFFormer/'

    os.makedirs(model_path, exist_ok=True)    
    
    segnet_name = 'AGFFormer'

    num_classes = 17
    num_neighbor = 32 
    num_epochs = 200
    num_workers = 32
    train_batch_size = 16
    val_batch_size = 1
    num_batches_to_print =2000
    lr = 0.001
 
    
    save_model_threshold = 0.9
    
    model_name_path = '{}_{}classes_{}k_{}epochs_{}ncells_{}batchsize_{}lr'
    model_name_path = model_name_path.format(segnet_name, num_classes, num_neighbor, num_epochs, ncells, train_batch_size, lr)
    
    model_path = os.path.join(model_path, model_name_path)
    os.makedirs(model_path, exist_ok=True)  
    
    checkpoint_name = 'latest_checkpoint.tar'
    train_loss_csv_file = 'losses_{}_{}classes_{}k_{}epochs_{}ncells_{}batchsize_{}lr.csv'
    train_loss_csv_file = train_loss_csv_file.format(segnet_name, num_classes, num_neighbor, num_epochs, ncells, train_batch_size, lr)
     
    # set dataset
    training_dataset = Mesh_Dataset(data_list_path=train_list_path, labels_dir=labels_dir, num_classes=num_classes, patch_size=ncells)
    test_dataset = Mesh_Dataset(data_list_path=test_list_path, labels_dir=labels_dir, num_classes=num_classes, patch_size=ncells)
    
    train_loader = DataLoader(dataset=training_dataset, batch_size=train_batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(dataset=test_dataset, batch_size=val_batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

 
    model = AGFFormer_seg(num_classes=num_classes, num_channels=6)
    model = torch.nn.DataParallel(model).to(device)
    



    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.8)
    
    

    losses, mdsc, msen, mppv = [], [], [], []
    test_losses, test_mdsc, test_msen, test_mppv = [], [], [], []

    best_test_dsc = 0.0

    #cudnn
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.enabled = True

    LEARNING_RATE_CLIP = 1e-5  
    class_weights = torch.ones(num_classes).to(device, dtype=torch.float)
    for epoch in range(num_epochs):
 
        lr = max(optimizer.param_groups[0]['lr'], LEARNING_RATE_CLIP)
        optimizer.param_groups[0]['lr'] = lr
        
        # training
        model.train()
        
        running_loss = 0.0
        running_mdsc = 0.0
        running_msen = 0.0
        running_mppv = 0.0
        loss_epoch = 0.0
        mdsc_epoch = 0.0
        msen_epoch = 0.0
        mppv_epoch = 0.0
        for i_batch, batched_sample in enumerate(train_loader): 
            
            inputs = batched_sample['cells'].to(device, dtype=torch.float) 
            labels = batched_sample['labels'].to(device, dtype=torch.long) 
            
            one_hot_labels = nn.functional.one_hot(labels[:, 0, :], num_classes=num_classes) 
            
            # zero the parameter gradients
            optimizer.zero_grad()

            # forward + backward + optimize
            outputs= model(inputs) 
            
            pred = outputs.contiguous().view(-1, num_classes)
            labels = labels.view(-1, 1)[:, 0]
            loss = F.nll_loss(pred, labels)
            
            
            dsc = weighting_DSC(outputs, one_hot_labels, class_weights)
            sen = weighting_SEN(outputs, one_hot_labels, class_weights)
            ppv = weighting_PPV(outputs, one_hot_labels, class_weights)
            loss.backward()
            optimizer.step()

 
            
            # print statistics
            running_loss += loss.item()
            running_mdsc += dsc.item()
            running_msen += sen.item()
            running_mppv += ppv.item()
            loss_epoch += loss.item()
            mdsc_epoch += dsc.item()
            msen_epoch += sen.item()
            mppv_epoch += ppv.item()
            if i_batch % num_batches_to_print == num_batches_to_print-1:  
                print('[Epoch: {0}/{1}, Batch: {2}/{3}] loss: {4}, dsc: {5}, sen: {6}, ppv: {7}'.format(epoch+1, num_epochs, i_batch+1, len(train_loader), running_loss/num_batches_to_print, running_mdsc/num_batches_to_print, running_msen/num_batches_to_print, running_mppv/num_batches_to_print))
                running_loss = 0.0
                running_mdsc = 0.0
                running_msen = 0.0
                running_mppv = 0.0

        losses.append(loss_epoch/len(train_loader))
        mdsc.append(mdsc_epoch/len(train_loader))
        msen.append(msen_epoch/len(train_loader))
        mppv.append(mppv_epoch/len(train_loader))


        loss_epoch = 0.0
        mdsc_epoch = 0.0
        msen_epoch = 0.0
        mppv_epoch = 0.0

        scheduler.step()
        
        #test
        model.eval()
        with torch.no_grad():
            running_test_loss = 0.0
            running_test_mdsc = 0.0
            running_test_msen = 0.0
            running_test_mppv = 0.0
            test_loss_epoch = 0.0
            test_mdsc_epoch = 0.0
            test_msen_epoch = 0.0
            test_mppv_epoch = 0.0
            for i_batch, batched_test_sample in enumerate(test_loader): 
                inputs = batched_test_sample['cells'].to(device, dtype=torch.float)  
                labels = batched_test_sample['labels'].to(device, dtype=torch.long)  

                one_hot_labels = nn.functional.one_hot(labels[:, 0, :], num_classes=num_classes)  
                
                
                outputs = model(inputs)  
                
 
                pred = outputs.contiguous().view(-1, num_classes)
                labels = labels.view(-1, 1)[:, 0]
                loss = F.nll_loss(pred, labels)

                dsc = weighting_DSC(outputs, one_hot_labels, class_weights)
                sen = weighting_SEN(outputs, one_hot_labels, class_weights)
                ppv = weighting_PPV(outputs, one_hot_labels, class_weights)

                running_test_loss += loss.item()
                running_test_mdsc += dsc.item()
                running_test_msen += sen.item()
                running_test_mppv += ppv.item()
                test_loss_epoch += loss.item()
                test_mdsc_epoch += dsc.item()
                test_msen_epoch += sen.item()
                test_mppv_epoch += ppv.item()

                if i_batch % num_batches_to_print == num_batches_to_print-1:   
                    print('[Epoch: {0}/{1}, test batch: {2}/{3}] test_loss: {4}, test_dsc: {5}, test_sen: {6}, test_ppv: {7}'.format(epoch+1, num_epochs, i_batch+1, len(test_loader), running_test_loss/num_batches_to_print, running_test_mdsc/num_batches_to_print, running_test_msen/num_batches_to_print, running_test_mppv/num_batches_to_print))
                    running_test_loss = 0.0
                    running_test_mdsc = 0.0
                    running_test_msen = 0.0
                    running_test_mppv = 0.0

            # record losses and metrics
            test_losses.append(test_loss_epoch/len(test_loader))
            test_mdsc.append(test_mdsc_epoch/len(test_loader))
            test_msen.append(test_msen_epoch/len(test_loader))
            test_mppv.append(test_mppv_epoch/len(test_loader))

            # reset
            test_loss_epoch = 0.0
            test_mdsc_epoch = 0.0
            test_msen_epoch = 0.0
            test_mppv_epoch = 0.0

            # output current status
            model_ref = model.module if hasattr(model, 'module') else model
            dgfm_gammas = [
                m.effective_gamma()
                for m in model_ref.dgfmpp_list
            ]

            print(
                '*****\n'
                'Epoch: {}/{}, loss: {}, dsc: {}, sen: {}, ppv: {}\n'
                '         test_loss: {}, test_dsc: {}, test_sen: {}, test_ppv: {}\n'
                '         DGFM gamma: {}\n'
                '*****'.format(
                    epoch+1, num_epochs,
                    losses[-1], mdsc[-1], msen[-1], mppv[-1],
                    test_losses[-1], test_mdsc[-1], test_msen[-1], test_mppv[-1],
                    ['{:.4f}'.format(g) for g in dgfm_gammas]
                )
            )

 

        # save only the actual best model
        if test_mdsc[-1] > best_test_dsc:
            best_test_dsc = test_mdsc[-1]

            model_ref = model.module if hasattr(model, 'module') else model
            dgfm_gammas = [
                m.effective_gamma()
                for m in model_ref.dgfmpp_list
            ]

            torch.save(
                {
                    'epoch': epoch + 1,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'losses': losses,
                    'mdsc': mdsc,
                    'msen': msen,
                    'mppv': mppv,
                    'test_losses': test_losses,
                    'test_mdsc': test_mdsc,
                    'test_msen': test_msen,
                    'test_mppv': test_mppv,
                    'dgfm_gammas': dgfm_gammas,
                },
                os.path.join(
                    model_path,
                    "BEST_"
                    + format(best_test_dsc, '.4f')
                    + "_epoch"
                    + str(epoch + 1)
                    + ".tar"
                )
            )
            
            
        # save all losses and metrics data
        pd_dict = {'loss': losses, 'DSC': mdsc, 'SEN': msen, 'PPV': mppv, 'test_loss': test_losses, 'test_DSC': test_mdsc, 'test_SEN': test_msen, 'test_PPV': test_mppv,'Learning rate':lr}
        stat = pd.DataFrame(pd_dict)
        stat.to_csv(os.path.join(model_path, train_loss_csv_file))

        
        end_time = datetime.datetime.now()
        total_time_s = (end_time - start_time).total_seconds()
        print('time: ', total_time_s, 's')
        print('time: ', total_time_s/3600, 'h')
print(max(test_mdsc))
print(len(train_loader)*train_batch_size,len(test_loader)*val_batch_size) 