import io
import struct
import unittest
import zlib

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.testclient import TestClient
from PIL import Image

from image_upload import MAX_UPLOAD_BYTES, UploadBodyLimit, load_image


class ImageUploadTests(unittest.IsolatedAsyncioTestCase):
    async def test_accepts_small_image(self):
        content = io.BytesIO()
        Image.new('RGB', (2, 2), 'red').save(content, format='PNG')
        content.seek(0)
        image = await load_image(UploadFile(file=content))
        self.assertEqual(image.size, (2, 2))
        self.assertEqual(image.mode, 'RGB')

    async def test_rejects_oversized_file(self):
        with self.assertRaises(HTTPException) as raised:
            await load_image(UploadFile(file=io.BytesIO(b'x' * (MAX_UPLOAD_BYTES + 1))))
        self.assertEqual(raised.exception.status_code, 413)

    async def test_rejects_decompression_bomb_before_pixel_allocation(self):
        def chunk(kind, data):
            return struct.pack('!I', len(data)) + kind + data + struct.pack('!I', zlib.crc32(kind + data))
        png = b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('!IIBBBBB', 65535, 65535, 8, 2, 0, 0, 0))
        png += chunk(b'IDAT', zlib.compress(b'\x00\x00\x00\x00')) + chunk(b'IEND', b'')
        with self.assertRaises(HTTPException) as raised:
            await load_image(UploadFile(file=io.BytesIO(png)))
        self.assertEqual(raised.exception.status_code, 413)


class RequestBodyLimitTests(unittest.TestCase):
    def test_rejects_chunked_and_declared_oversized_bodies(self):
        app = FastAPI()
        app.add_middleware(UploadBodyLimit, max_bytes=16)

        @app.post('/')
        async def read(request: Request):
            return {'size': len(await request.body())}

        with TestClient(app) as client:
            self.assertEqual(client.post('/', content=b'ok').status_code, 200)
            self.assertEqual(client.post('/', content=b'x' * 17).status_code, 413)
            self.assertEqual(client.post('/', content=iter([b'x' * 8, b'x' * 9])).status_code, 413)
