"""Bound uploads and image decoding before allocating model input tensors."""
import io

from fastapi import HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from starlette.responses import JSONResponse

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 16_000_000


class UploadBodyLimit:
    def __init__(self, app, max_bytes=MAX_UPLOAD_BYTES + 1024 * 1024):
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http':
            return await self.app(scope, receive, send)
        length = dict(scope.get('headers', [])).get(b'content-length')
        if length is not None:
            try:
                oversized = int(length) > self.max_bytes
            except ValueError:
                oversized = True
            if oversized:
                return await JSONResponse({'detail': 'Request body too large'}, status_code=413)(scope, receive, send)
        received = 0

        async def limited_receive():
            nonlocal received
            message = await receive()
            if message['type'] == 'http.request':
                received += len(message.get('body', b''))
                if received > self.max_bytes:
                    raise HTTPException(status_code=413, detail='Request body too large')
            return message

        await self.app(scope, limited_receive, send)


async def load_image(file: UploadFile) -> Image.Image:
    contents = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail='Image upload too large')
    try:
        with Image.open(io.BytesIO(contents)) as image:
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise HTTPException(status_code=413, detail='Image dimensions too large')
            return image.convert('RGB')
    except Image.DecompressionBombError as exc:
        raise HTTPException(status_code=413, detail='Image dimensions too large') from exc
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail='Invalid image file') from exc
