# '''
# by lyuwenyu
# '''
# import time 
# import json
# import datetime

# import torch 

# from src.misc import dist
# from src.data import get_coco_api_from_dataset

# from .solver import BaseSolver
# from .det_engine import train_one_epoch, evaluate


# class DetSolver(BaseSolver):
    
#     def fit(self, ):
#         print("Start training")
#         self.train()

#         args = self.cfg 
        
#         n_parameters = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
#         print('number of params:', n_parameters)

#         base_ds = get_coco_api_from_dataset(self.val_dataloader.dataset)
#         # best_stat = {'coco_eval_bbox': 0, 'coco_eval_masks': 0, 'epoch': -1, }
#         best_stat = {'epoch': -1, }

#         start_time = time.time()
#         for epoch in range(self.last_epoch + 1, args.epoches):
#             if dist.is_dist_available_and_initialized():
#                 self.train_dataloader.sampler.set_epoch(epoch)
            
#             train_stats = train_one_epoch(
#                 self.model, self.criterion, self.train_dataloader, self.optimizer, self.device, epoch,
#                 args.clip_max_norm, print_freq=args.log_step, ema=self.ema, scaler=self.scaler)

#             self.lr_scheduler.step()
            
#             if self.output_dir:
#                 checkpoint_paths = [self.output_dir / 'checkpoint.pth']
#                 # extra checkpoint before LR drop and every 100 epochs
#                 if (epoch + 1) % args.checkpoint_step == 0:
#                     checkpoint_paths.append(self.output_dir / f'checkpoint{epoch:04}.pth')
#                 for checkpoint_path in checkpoint_paths:
#                     dist.save_on_master(self.state_dict(epoch), checkpoint_path)

#             module = self.ema.module if self.ema else self.model
#             test_stats, coco_evaluator = evaluate(
#                 module, self.criterion, self.postprocessor, self.val_dataloader, base_ds, self.device, self.output_dir
#             )

#             # TODO 
#             for k in test_stats.keys():
#                 if k in best_stat:
#                     best_stat['epoch'] = epoch if test_stats[k][0] > best_stat[k] else best_stat['epoch']
#                     best_stat[k] = max(best_stat[k], test_stats[k][0])
#                 else:
#                     best_stat['epoch'] = epoch
#                     best_stat[k] = test_stats[k][0]
#             print('best_stat: ', best_stat)


#             log_stats = {**{f'train_{k}': v for k, v in train_stats.items()},
#                         **{f'test_{k}': v for k, v in test_stats.items()},
#                         'epoch': epoch,
#                         'n_parameters': n_parameters}

#             if self.output_dir and dist.is_main_process():
#                 with (self.output_dir / "log.txt").open("a") as f:
#                     f.write(json.dumps(log_stats) + "\n")

#                 # for evaluation logs
#                 if coco_evaluator is not None:
#                     (self.output_dir / 'eval').mkdir(exist_ok=True)
#                     if "bbox" in coco_evaluator.coco_eval:
#                         filenames = ['latest.pth']
#                         if epoch % 50 == 0:
#                             filenames.append(f'{epoch:03}.pth')
#                         for name in filenames:
#                             torch.save(coco_evaluator.coco_eval["bbox"].eval,
#                                     self.output_dir / "eval" / name)

#         total_time = time.time() - start_time
#         total_time_str = str(datetime.timedelta(seconds=int(total_time)))
#         print('Training time {}'.format(total_time_str))


#     def val(self, ):
#         self.eval()

#         base_ds = get_coco_api_from_dataset(self.val_dataloader.dataset)
        
#         module = self.ema.module if self.ema else self.model
#         test_stats, coco_evaluator = evaluate(module, self.criterion, self.postprocessor,
#                 self.val_dataloader, base_ds, self.device, self.output_dir)
                
#         if self.output_dir:
#             dist.save_on_master(coco_evaluator.coco_eval["bbox"].eval, self.output_dir / "eval.pth")
        
#         return
'''
by lyuwenyu
'''
import time 
import json
import datetime
import glob
import os

import torch 

from src.misc import dist
from src.data import get_coco_api_from_dataset

from .solver import BaseSolver
from .det_engine import train_one_epoch, evaluate


class DetSolver(BaseSolver):
    
    def fit(self, ):
        print("Start training")
        self.train()

        args = self.cfg 
        
        n_parameters = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print('number of params:', n_parameters)

        base_ds = get_coco_api_from_dataset(self.val_dataloader.dataset)
        best_stat = {'epoch': -1, }

        start_time = time.time()
        for epoch in range(self.last_epoch + 1, args.epoches):
            if dist.is_dist_available_and_initialized():
                self.train_dataloader.sampler.set_epoch(epoch)
            
            train_stats = train_one_epoch(
                self.model, self.criterion, self.train_dataloader, self.optimizer, self.device, epoch,
                args.clip_max_norm, print_freq=args.log_step, ema=self.ema, scaler=self.scaler)

            self.lr_scheduler.step()
            
            # ========== 修改开始：自适应检查点保存 ==========
            if self.output_dir:
                # 总是保存主检查点（覆盖更新）
                checkpoint_paths = [self.output_dir / 'checkpoint.pth']
                
                # 判断是否应该保存带epoch编号的检查点
                epoch_num = epoch + 1  # 转为1起始
                should_save_epoch_checkpoint = False
                
                # 核心逻辑：前65轮每10轮保存，65轮后每轮保存
                if epoch_num <= 65:
                    # 前65轮：每10轮保存一次
                    if epoch_num % 10 == 0:
                        should_save_epoch_checkpoint = True
                else:
                    # 65轮之后：每轮都保存
                    should_save_epoch_checkpoint = True
                
                # 总是保存最后一个epoch
                if epoch == args.epoches - 1:
                    should_save_epoch_checkpoint = True
                
                # 保存带epoch编号的检查点
                if should_save_epoch_checkpoint:
                    epoch_checkpoint = self.output_dir / f'checkpoint{epoch:04}.pth'
                    checkpoint_paths.append(epoch_checkpoint)
                
                # 保存所有检查点
                for checkpoint_path in checkpoint_paths:
                    dist.save_on_master(self.state_dict(epoch), checkpoint_path)
                
                # 清理旧检查点（可选，保持最近25个）
                self._cleanup_old_checkpoints(keep_last_n=25)
            # ========== 修改结束 ==========

            module = self.ema.module if self.ema else self.model
            test_stats, coco_evaluator = evaluate(
                module, self.criterion, self.postprocessor, self.val_dataloader, base_ds, self.device, self.output_dir
            )

            for k in test_stats.keys():
                if k in best_stat:
                    best_stat['epoch'] = epoch if test_stats[k][0] > best_stat[k] else best_stat['epoch']
                    best_stat[k] = max(best_stat[k], test_stats[k][0])
                else:
                    best_stat['epoch'] = epoch
                    best_stat[k] = test_stats[k][0]
            print('best_stat: ', best_stat)

            log_stats = {**{f'train_{k}': v for k, v in train_stats.items()},
                        **{f'test_{k}': v for k, v in test_stats.items()},
                        'epoch': epoch,
                        'n_parameters': n_parameters}

            if self.output_dir and dist.is_main_process():
                with (self.output_dir / "log.txt").open("a") as f:
                    f.write(json.dumps(log_stats) + "\n")

                if coco_evaluator is not None:
                    (self.output_dir / 'eval').mkdir(exist_ok=True)
                    if "bbox" in coco_evaluator.coco_eval:
                        filenames = ['latest.pth']
                        if epoch % 50 == 0:
                            filenames.append(f'{epoch:03}.pth')
                        for name in filenames:
                            torch.save(coco_evaluator.coco_eval["bbox"].eval,
                                    self.output_dir / "eval" / name)

        total_time = time.time() - start_time
        total_time_str = str(datetime.timedelta(seconds=int(total_time)))
        print('Training time {}'.format(total_time_str))

    def _cleanup_old_checkpoints(self, keep_last_n: int = 25):
        """清理旧的检查点文件，保留最新的n个"""
        if not self.output_dir:
            return
            
        try:
            # 找到所有 checkpoint{数字}.pth 文件
            checkpoint_pattern = str(self.output_dir / 'checkpoint[0-9][0-9][0-9][0-9].pth')
            checkpoint_files = glob.glob(checkpoint_pattern)
            
            # 按文件名中的数字排序
            def extract_epoch_number(filepath):
                filename = os.path.basename(filepath)
                # 提取 "checkpoint" 后面的4位数字
                number_str = filename.replace('checkpoint', '').replace('.pth', '')
                try:
                    return int(number_str)
                except:
                    return -1
            
            checkpoint_files.sort(key=extract_epoch_number)
            
            # 删除多余的检查点（保留最新的 keep_last_n 个）
            if len(checkpoint_files) > keep_last_n:
                files_to_remove = checkpoint_files[:-keep_last_n]
                for filepath in files_to_remove:
                    os.remove(filepath)
                    print(f"[Cleanup] Removed old checkpoint: {os.path.basename(filepath)}")
                    
        except Exception as e:
            print(f"[Warning] Failed to clean up old checkpoints: {e}")

    def val(self, ):
        self.eval()

        base_ds = get_coco_api_from_dataset(self.val_dataloader.dataset)
        
        module = self.ema.module if self.ema else self.model
        test_stats, coco_evaluator = evaluate(module, self.criterion, self.postprocessor,
                self.val_dataloader, base_ds, self.device, self.output_dir)
                
        if self.output_dir:
            dist.save_on_master(coco_evaluator.coco_eval["bbox"].eval, self.output_dir / "eval.pth")
        
        return