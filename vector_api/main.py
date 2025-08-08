from fastapi import FastAPI
from vector_api.router import router


app = FastAPI()
app.include_router(router)
