# AuraFace Recognition System

This is side project for unemployed person. I am using this script to make my hyprland setup more secure and not one will touch my computer when I am away.

## Installation

### Installation
```bash
# Install Python dependencies
pip install -r requirements.txt

# The AuraFace model will be automatically downloaded on first use
```

## Usage

### 📸 Image-Based Operations

#### Register a Face

I am not using this feature, but you can register a face from an image file:

```bash
python registration.py --name "Mohammed" --image path/to/image.jpg
```
I am using this way to register face:
```bash
python registration.py camera --name "Mohammed"
```
and this better way

```bash
python registration.py auto --name "Mohammed"
```

#### Recognize a Face

Also, you can recognize a face from an image file:
but I am using camera for this.

```bash
python recognition.py --image path/to/unknown.jpg
python recognition.py --image path/to/unknown.jpg --threshold 0.7
```

#### Recognize in Speed Mode
```bash
python recognition.py camera --speed-mode 1
```

#### Recognize with headless mode
```bash
python recognition.py camera --headless
```

The system uses a centralized configuration in `config.py`:

```python
# Default settings
DEFAULT_CAMERA_ID = 2          # IR camera device
DEFAULT_THRESHOLD = 0.6        # Recognition threshold
DEFAULT_RESOLUTION = (640, 480) # Camera resolution
AURAFACE_REPO = "fal/AuraFace-v1" # Model repository
```
## Contributing

1. Follow clean architecture principles
2. Add type annotations for all new code
3. Include unit tests for new functionality
4. Update documentation for API changes

## License

Do what ever you want with this code. I don't care.
