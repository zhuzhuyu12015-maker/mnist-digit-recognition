"""显式执行时才加载数据和训练。"""
import argparse
from pathlib import Path
import torch
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets
from torch.optim.lr_scheduler import StepLR

from .model import Net
from .common import DEFAULT_DATA, ROOT, mnist_transform

def train(args, model, device, train_loader, optimizer, epoch):
    model.train()
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = F.nll_loss(output, target)
        loss.backward()
        optimizer.step()
        if batch_idx % args.log_interval == 0:
            print('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                epoch, batch_idx * len(data), len(train_loader.dataset),
                100. * batch_idx / len(train_loader), loss.item()))
        if args.dry_run:
            break


def test(model, device, test_loader, max_batches=None):
    model.eval()
    test_loss = 0
    correct = 0
    samples = 0
    with torch.no_grad():
        for batch_idx, (data, target) in enumerate(test_loader):
            if max_batches is not None and batch_idx >= max_batches:
                break
            data, target = data.to(device), target.to(device)
            output = model(data)
            samples += len(target)
            test_loss += F.nll_loss(output, target, reduction='sum').item()  # sum up batch loss
            pred = output.argmax(dim=1, keepdim=True)  # get the index of the max log-probability
            correct += pred.eq(target.view_as(pred)).sum().item()

    test_loss /= samples

    print('\nTest set: Average loss: {:.4f}, Accuracy: {}/{} ({:.0f}%)\n'.format(
        test_loss, correct, samples,
        100. * correct / samples))


def main():
    # Training settings
    parser = argparse.ArgumentParser(description='PyTorch MNIST Example')
    parser.add_argument('--batch-size', type=int, default=64, metavar='N',
                        help='input batch size for training (default: 64)')
    parser.add_argument('--test-batch-size', type=int, default=1000, metavar='N',
                        help='input batch size for testing (default: 1000)')
    parser.add_argument('--epochs', type=int, default=14, metavar='N',
                        help='number of epochs to train (default: 14)')
    parser.add_argument('--lr', type=float, default=1.0, metavar='LR',
                        help='learning rate (default: 1.0)')
    parser.add_argument('--gamma', type=float, default=0.7, metavar='M',
                        help='Learning rate step gamma (default: 0.7)')
    parser.add_argument('--no-accel', action='store_true',
                        help='disables accelerator')
    parser.add_argument('--dry-run', action='store_true',
                        help='one training batch and one validation batch; never save weights')
    parser.add_argument('--seed', type=int, default=1, metavar='S',
                        help='random seed (default: 1)')
    parser.add_argument('--log-interval', type=int, default=10, metavar='N',
                        help='how many batches to wait before logging training status')
    parser.add_argument('--save-model', action='store_true', 
                        help='For Saving the current Model')
    parser.add_argument("--data-dir", type=str, default=str(DEFAULT_DATA))
    parser.add_argument("--weights", type=str, default=str(ROOT / "models" / "mnist_cnn_trained.pt"))
    parser.add_argument("--overwrite", action="store_true",
                        help="allow replacing an existing output weight file")
    args = parser.parse_args()
    output = Path(args.weights).expanduser()
    if args.save_model and not args.dry_run:
        if output.exists() and not args.overwrite:
            parser.error(f"Output already exists: {output}; use --overwrite to replace it")
        if output.exists() and not output.is_file():
            parser.error(f"Output is not a file: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)

    use_accel = not args.no_accel and torch.cuda.is_available()

    torch.manual_seed(args.seed)

    if use_accel:
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    train_kwargs = {'batch_size': args.batch_size}
    test_kwargs = {'batch_size': args.test_batch_size}
    if use_accel:
        accel_kwargs = {'num_workers': 1,
                        'persistent_workers': True,
                       'pin_memory': True,
                       'shuffle': False}
        train_kwargs.update(accel_kwargs)
        test_kwargs.update(accel_kwargs)

    transform = mnist_transform()
    dataset1 = datasets.MNIST(args.data_dir, train=True, download=True,
                       transform=transform)
    dataset2 = datasets.MNIST(args.data_dir, train=False,
                       transform=transform)
    train_kwargs['shuffle'] = True
    train_loader = torch.utils.data.DataLoader(dataset1,**train_kwargs)
    test_loader = torch.utils.data.DataLoader(dataset2, **test_kwargs)

    model = Net().to(device)
    optimizer = optim.Adadelta(model.parameters(), lr=args.lr)

    scheduler = StepLR(optimizer, step_size=1, gamma=args.gamma)
    for epoch in range(1, args.epochs + 1):
        train(args, model, device, train_loader, optimizer, epoch)
        test(model, device, test_loader, max_batches=1 if args.dry_run else None)
        scheduler.step()
        if args.dry_run:
            break

    if args.save_model and not args.dry_run:
        # Exclusive creation also protects against a file appearing during training.
        with output.open("wb" if args.overwrite else "xb") as handle:
            torch.save(model.state_dict(), handle)


if __name__ == '__main__':
    main()
