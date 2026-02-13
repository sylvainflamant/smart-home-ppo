# Contributing to Smart Home PPO

Thank you for your interest in contributing to Smart Home PPO! This document provides guidelines and information for contributors.

## 🤝 How to Contribute

### Reporting Issues

1. **Check existing issues** first to avoid duplicates
2. **Use issue templates** when available
3. **Provide detailed information**:
   - Python version and OS
   - CUDA version (if using GPU)
   - Complete error messages
   - Steps to reproduce
   - Expected vs actual behavior

### Submitting Changes

1. **Fork the repository**
2. **Create a feature branch**: `git checkout -b feature/amazing-feature`
3. **Make your changes** following our coding standards
4. **Test your changes** thoroughly
5. **Commit with clear messages**: `git commit -m 'Add amazing feature'`
6. **Push to your fork**: `git push origin feature/amazing-feature`
7. **Submit a Pull Request**

## 🛠️ Development Setup

### Prerequisites

- Python 3.9+
- Git
- CUDA 11.8+ (optional, for GPU development)

### Local Development

```bash
# Clone your fork
git clone https://github.com/yourusername/smart-home-ppo.git
cd smart-home-ppo

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install development dependencies
pip install pytest pytest-cov black flake8 pre-commit

# Set up pre-commit hooks
pre-commit install

# Verify setup
python working_ppo_test.py
```

## 📝 Coding Standards

### Python Style

- **Follow PEP 8** with line length up to 127 characters
- **Use Black** for code formatting: `black src/`
- **Use meaningful variable names** and docstrings
- **Type hints** are encouraged for new code

### Code Organization

```python
# File header example
#!/usr/bin/env python3
"""
Module description here.

This module provides functionality for...
"""

import standard_library
import third_party_library

from local_module import LocalClass

# Constants
CONSTANT_VALUE = 42

class MyClass:
    """Class docstring."""
    
    def __init__(self, param: int):
        """Initialize with parameter."""
        self.param = param
    
    def method(self) -> str:
        """Method docstring with return type."""
        return f"Value: {self.param}"
```

### Documentation

- **Docstrings** for all classes and functions
- **Type hints** for function parameters and returns
- **Comments** for complex logic
- **README updates** for new features

## 🧪 Testing

### Running Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src

# Run specific test file
pytest tests/test_environment.py

# Run with verbose output
pytest -v
```

### Writing Tests

- **Test files** should be in `tests/` directory
- **Test functions** should start with `test_`
- **Use descriptive test names**: `test_environment_reset_returns_correct_shape`
- **Test edge cases** and error conditions
- **Mock external dependencies** when appropriate

### Test Categories

1. **Unit Tests**: Individual components
2. **Integration Tests**: Component interactions
3. **Environment Tests**: RL environment functionality
4. **Training Tests**: Model training verification
5. **GPU Tests**: CUDA functionality (when available)

## 🏗️ Architecture Guidelines

### Environment Development

- **Inherit from `gymnasium.Env`**
- **Implement all required methods**: `reset()`, `step()`, `render()`
- **Define observation and action spaces** clearly
- **Document reward function** thoroughly
- **Handle edge cases** gracefully

### Agent Development

- **Use Stable-Baselines3** as base when possible
- **Implement proper device handling** (CPU/CUDA)
- **Add model saving/loading** functionality
- **Include training progress tracking**
- **Optimize for both training and inference**

### Training Scripts

- **Clear command-line interface**
- **Progress monitoring** and logging
- **Checkpoint saving** at regular intervals
- **Error handling** and recovery
- **Resource cleanup** on exit

## 📊 Performance Guidelines

### Memory Management

- **Use `torch.no_grad()`** for inference
- **Clear CUDA cache** when appropriate
- **Monitor memory usage** during training
- **Implement batch processing** for large datasets

### Training Optimization

- **Use appropriate batch sizes** for your hardware
- **Implement learning rate scheduling**
- **Add early stopping** when beneficial
- **Profile code** for bottlenecks

## 🔍 Code Review Process

### Before Submitting

- [ ] Code follows style guidelines
- [ ] Tests pass locally
- [ ] Documentation is updated
- [ ] No debugging code left in
- [ ] Performance impact considered

### Review Criteria

1. **Functionality**: Does it work as intended?
2. **Code Quality**: Is it readable and maintainable?
3. **Testing**: Are there adequate tests?
4. **Documentation**: Is it properly documented?
5. **Performance**: Does it impact system performance?
6. **Compatibility**: Works with supported Python/CUDA versions?

## 🚀 Release Process

### Version Numbering

We follow [Semantic Versioning](https://semver.org/):
- **MAJOR**: Incompatible API changes
- **MINOR**: New functionality (backward compatible)
- **PATCH**: Bug fixes (backward compatible)

### Release Checklist

- [ ] All tests pass
- [ ] Documentation updated
- [ ] CHANGELOG.md updated
- [ ] Version number bumped
- [ ] Release notes prepared
- [ ] Tagged in git

## 🎯 Areas for Contribution

### High Priority

- **Performance optimization** for training speed
- **Memory usage reduction** for large models
- **Additional environment variants**
- **Improved documentation** and tutorials
- **Bug fixes** and stability improvements

### Medium Priority

- **New RL algorithms** (SAC, TD3, etc.)
- **Hyperparameter optimization** tools
- **Visualization improvements**
- **Additional analysis tools**
- **Cross-platform compatibility**

### Low Priority

- **Code refactoring** for maintainability
- **Additional test coverage**
- **Performance benchmarking**
- **Example notebooks**
- **Integration with other frameworks**

## 📞 Getting Help

### Communication Channels

- **GitHub Issues**: Bug reports and feature requests
- **GitHub Discussions**: General questions and ideas
- **Pull Request Comments**: Code-specific discussions

### Resources

- **Documentation**: Complete docs in repository
- **Examples**: Working examples in `/examples`
- **Tests**: Reference implementations in `/tests`
- **Issues**: Check existing issues for similar problems

## 🙏 Recognition

Contributors will be recognized in:
- **CONTRIBUTORS.md** file
- **Release notes** for significant contributions
- **GitHub contributors** page
- **Special mentions** for major features

## 📄 License

By contributing, you agree that your contributions will be licensed under the MIT License.

---

Thank you for contributing to Smart Home PPO! 🚀