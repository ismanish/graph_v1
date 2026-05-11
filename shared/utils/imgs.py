from PIL import Image
from pdf2image import convert_from_path
import io
from io import BytesIO
import base64

def get_image_resolution(image_path):
    """
    Get the resolution of an image in pixels.
    """
    with Image.open(image_path) as img:
        width, height = img.size
    return width, height

# TODO: these fellas should go to image utils
# Function to encode the image
async def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")
    
def pdf_to_base64_images(pdf_path):
    # Convert PDF pages to images
    images = convert_from_path(pdf_path)
    
    base64_images = []
    
    for image in images:
        # Save image to a binary buffer
        img_byte_arr = io.BytesIO()
        image.save(img_byte_arr, format='JPEG')
        binary_data = img_byte_arr.getvalue()
        
        # Convert binary to base64
        base64_str = base64.b64encode(binary_data).decode('utf-8')
        base64_images.append(base64_str)
    
    return base64_images

# capping max image size for processing to avoid hitting API limits
def resize_base64_image(img_b64, max_size=2000):
    """
    Resize a single base64-encoded image to fit within max_size x max_size
    while preserving aspect ratio.

    Args:
        img_b64 (str): Base64-encoded image string.
        max_size (int): Maximum width or height in pixels.

    Returns:
        str: Resized base64-encoded image string.
    """
    # Decode base64 string to bytes
    image_data = base64.b64decode(img_b64)
    image = Image.open(BytesIO(image_data))

    # Preserve aspect ratio
    image.thumbnail((max_size, max_size), Image.LANCZOS)

    # Save resized image to buffer
    buffer = BytesIO()
    image.save(buffer, format=image.format or 'PNG')  # default to PNG if format is None
    buffer.seek(0)

    # Encode buffer back to base64
    resized_b64 = base64.b64encode(buffer.read()).decode('utf-8')
    return resized_b64

def get_and_resize_page_img(path, max_size=2000):
    page_imgs = pdf_to_base64_images(path)
    page_imgs = [resize_base64_image(img, max_size) for img in page_imgs]  # Resize images to avoid hitting API limits
    return page_imgs

