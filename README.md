# CRFNet

A Python package for CRFNet functionality.

## Features

- Modern Python package structure
- Comprehensive testing with pytest
- Code formatting with Black
- Type checking with MyPy
- Documentation with Sphinx
- Continuous integration ready

## Installation

### From PyPI (when published)

```bash
pip install crfnet
```

### From source

```bash
git clone https://github.com/yourusername/crfnet.git
cd crfnet
pip install -e .
```

### For development

```bash
git clone https://github.com/yourusername/crfnet.git
cd crfnet
pip install -e ".[dev]"
```

## Usage

```python
from crfnet import CRFNet

# Create an instance
model = CRFNet()

# Use the model
result = model.process(data)
```

### Command Line Interface

```bash
crfnet --help
```

## Development

### Setting up development environment

1. Clone the repository
2. Create a virtual environment:
   ```bash
   python -m venv venv
   venv\Scripts\activate  # On Windows
   # or
   source venv/bin/activate  # On Linux/Mac
   ```
3. Install in development mode:
   ```bash
   pip install -e ".[dev]"
   ```

### Running tests

```bash
pytest
```

### Code formatting

```bash
black src tests
```

### Type checking

```bash
mypy src
```

### Pre-commit hooks

Install pre-commit hooks to automatically format code and run checks:

```bash
pre-commit install
```

## Project Structure

```
crfnet/
├── src/
│   └── crfnet/
│       ├── __init__.py
│       ├── core.py
│       └── cli.py
├── tests/
│   ├── __init__.py
│   ├── test_core.py
│   └── test_cli.py
├── docs/
│   └── index.md
├── .github/
│   └── copilot-instructions.md
├── setup.py
├── pyproject.toml
├── requirements.txt
├── requirements-dev.txt
├── README.md
├── LICENSE
└── .gitignore
```

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Changelog

### [0.1.0] - 2025-06-28

- Initial release
- Basic CRFNet functionality
- CLI interface
- Comprehensive testing setup
