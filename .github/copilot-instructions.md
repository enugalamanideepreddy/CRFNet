<!-- Use this file to provide workspace-specific custom instructions to Copilot. For more details, visit https://code.visualstudio.com/docs/copilot/copilot-customization#_use-a-githubcopilotinstructionsmd-file -->

# CRFNet Project Guidelines

This is a Python pip library project for CRFNet (Conditional Random Field Networks). When working with this codebase, please follow these guidelines:

## Code Style and Standards

- Follow PEP 8 style guidelines
- Use type hints for all function parameters and return values
- Include comprehensive docstrings for all classes and functions
- Use numpy-style docstrings
- Maintain line length of 88 characters (Black formatting)

## Project Structure

- Main package code is in `src/crfnet/`
- Tests are in `tests/` directory
- Documentation is in `docs/` directory
- Use pytest for testing
- Follow the existing package structure

## Dependencies

- NumPy is the primary dependency for numerical operations
- SciPy is available for advanced mathematical functions
- Use minimal external dependencies to keep the package lightweight
- All dependencies should be specified in requirements.txt and setup.py

## Testing

- Write comprehensive unit tests for all functionality
- Use pytest fixtures for reusable test components
- Test edge cases and error conditions
- Maintain high test coverage (aim for >90%)
- Mock external dependencies in tests

## Documentation

- Update README.md when adding new features
- Keep the documentation in docs/index.md current
- Include examples for new functionality
- Document CLI commands and their usage

## CLI Interface

- The package provides a command-line interface via `crfnet` command
- Support train, predict, demo, and info subcommands
- Use argparse for command-line argument parsing
- Provide helpful error messages and usage information

## Machine Learning Best Practices

- Validate input dimensions and data types
- Provide meaningful error messages for invalid inputs
- Support both numpy arrays and Python lists/dictionaries as input
- Include confidence scores and probability distributions in outputs
- Support model saving and loading with pickle

## Version Management

- Use semantic versioning (MAJOR.MINOR.PATCH)
- Update version in both setup.py and __init__.py
- Maintain a changelog for releases

## Development Workflow

- Use Black for code formatting
- Use MyPy for type checking
- Use Flake8 for linting
- Support pre-commit hooks for automated code quality checks
- Test on Python 3.8+ versions
