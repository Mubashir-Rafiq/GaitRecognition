import argparse
from datetime import datetime
import numpy as np
from sklearn.metrics import classification_report

from model.initialization import initialization
from model.utils.evaluator import evaluation_with_preds
from config import conf

def boolean_string(s):
    if s.upper() not in {'FALSE', 'TRUE'}:
        raise ValueError('Not a valid boolean string')
    return s.upper() == 'TRUE'

parser = argparse.ArgumentParser(description='Classification Report for GaitNet')
parser.add_argument('--iter', type=int, required=True,
                    help='Iteration of the checkpoint to load')
parser.add_argument('--batch_size', type=int, default=1,
                    help='Batch size for test')
parser.add_argument('--cache', default=False, type=boolean_string,
                    help='Cache all test data before transforming')
parser.add_argument('--output_file', type=str, default='classification_report.txt',
                    help='File to save the classification report')
opt = parser.parse_args()

# Initialize model
m = initialization(conf, test=opt.cache)[0]
print(f'Loading the model of iteration {opt.iter}...')
m.load(opt.iter)

# Transform test data
print('Transforming...')
time = datetime.now()
test_data = m.transform('test', opt.batch_size)
print('Transform complete. Cost:', datetime.now() - time)

# Evaluate and get predictions
print('Evaluating...')
acc, y_true, y_pred = evaluation_with_preds(test_data, conf['data'])

# Create classification report
target_names = [str(lbl) for lbl in sorted(set(y_true))]
report = classification_report(y_true, y_pred, target_names=target_names, digits=3)
print(report)

# Save to file
with open(opt.output_file, 'w') as f:
    f.write(report)

print(f"Classification report saved to {opt.output_file}")
