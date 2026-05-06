# Dockerfile (frontend) — builds the Vite app and serves it with Nginx.
#
# What: `npm run build` produces static files; Nginx serves them efficiently.
# Why: production frontends are usually static assets behind a small web server.
FROM node:20-alpine AS build

WORKDIR /app

COPY package.json package-lock.json ./
RUN npm ci

COPY . .

# This value is compiled into the browser bundle (see `src/api.js`).
ARG VITE_API_URL=http://localhost:8000
ENV VITE_API_URL=$VITE_API_URL

RUN npm run build

FROM nginx:1.27-alpine

COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /app/dist /usr/share/nginx/html

EXPOSE 80
