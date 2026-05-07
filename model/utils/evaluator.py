
import torch
import torch.nn.functional as F
import numpy as np


def cuda_dist(x, y):
    x = torch.from_numpy(x).cuda()
    y = torch.from_numpy(y).cuda()
    dist = torch.sum(x ** 2, 1).unsqueeze(1) + torch.sum(y ** 2, 1).unsqueeze(
        1).transpose(0, 1) - 2 * torch.matmul(x, y.transpose(0, 1))
    dist = torch.sqrt(F.relu(dist))
    return dist

def evaluation(data, config):
    dataset = config['dataset'].split('-')[0]
    feature, view, seq_type, label = data
    label = np.array(label)
    view_list = sorted(set(view))
    view_num = len(view_list)

    probe_seq_dict = {
        'CASIA': [['nm-05', 'nm-06'], ['bg-01', 'bg-02'], ['cl-01', 'cl-02']],

    }
    gallery_seq_dict = {
        'CASIA': [['nm-01', 'nm-02', 'nm-03', 'nm-04']],

    }

    num_rank = 5
    acc = np.zeros([len(probe_seq_dict[dataset]), view_num, view_num, num_rank])

    for (p, probe_seq) in enumerate(probe_seq_dict[dataset]):
        for gallery_seq in gallery_seq_dict[dataset]:
            for (v1, probe_view) in enumerate(view_list):
                for (v2, gallery_view) in enumerate(view_list):
                    gseq_mask = np.isin(seq_type, gallery_seq) & np.isin(view, [gallery_view])
                    pseq_mask = np.isin(seq_type, probe_seq) & np.isin(view, [probe_view])

                    if not np.any(gseq_mask) or not np.any(pseq_mask):
                        # leave acc as zeros for this combo and skip
                        continue

                    gallery_x = feature[gseq_mask, :]
                    gallery_y = label[gseq_mask]
                    probe_x = feature[pseq_mask, :]
                    probe_y = label[pseq_mask]

                    dist = cuda_dist(probe_x, gallery_x)
                    idx = dist.sort(1)[1].cpu().numpy()
                    acc[p, v1, v2, :] = np.round(
                        np.sum(
                            np.cumsum(
                                np.reshape(probe_y, [-1, 1]) == gallery_y[idx[:, 0:num_rank]],
                                1
                            ) > 0,
                            0
                        ) * 100 / dist.shape[0],
                        2
                    )
    return acc


def evaluation_with_preds(data, config):
    dataset = config['dataset'].split('-')[0]
    feature, view, seq_type, label = data
    label = np.array(label)
    view_list = sorted(set(view))
    view_num = len(view_list)

    probe_seq_dict = {
        'CASIA': [['nm-05', 'nm-06'], ['bg-01', 'bg-02'], ['cl-01', 'cl-02']],
    }
    gallery_seq_dict = {
        'CASIA': [['nm-01', 'nm-02', 'nm-03', 'nm-04']],
    }

    num_rank = 5
    acc = np.zeros([len(probe_seq_dict[dataset]), view_num, view_num, num_rank])

    y_true_list = []
    y_pred_list = []

    for (p, probe_seq) in enumerate(probe_seq_dict[dataset]):
        for gallery_seq in gallery_seq_dict[dataset]:
            for (v1, probe_view) in enumerate(view_list):
                for (v2, gallery_view) in enumerate(view_list):
                    gseq_mask = np.isin(seq_type, gallery_seq) & np.isin(view, [gallery_view])
                    pseq_mask = np.isin(seq_type, probe_seq) & np.isin(view, [probe_view])

                    if not np.any(gseq_mask) or not np.any(pseq_mask):
                        continue

                    gallery_x = feature[gseq_mask, :]
                    gallery_y = label[gseq_mask]
                    probe_x = feature[pseq_mask, :]
                    probe_y = label[pseq_mask]

                    dist = cuda_dist(probe_x, gallery_x)
                    idx = dist.sort(1)[1].cpu().numpy()

                    # Accuracy computation
                    acc[p, v1, v2, :] = np.round(
                        np.sum(
                            np.cumsum(
                                np.reshape(probe_y, [-1, 1]) == gallery_y[idx[:, 0:num_rank]],
                                1
                            ) > 0,
                            0
                        ) * 100 / dist.shape[0],
                        2
                    )

                    # Store predictions (Rank-1)
                    rank1_indices = idx[:, 0]
                    pred_labels = gallery_y[rank1_indices]
                    y_true_list.extend(probe_y.tolist())
                    y_pred_list.extend(pred_labels.tolist())

    return acc, y_true_list, y_pred_list

