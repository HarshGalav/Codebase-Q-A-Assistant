'use strict';

const http = require('http');

function createServer(handler) {
  return http.createServer(handler);
}

/**
 * Send a JSON body.
 */
res.json = function json(obj) {
  this.setHeader('Content-Type', 'application/json');
  return this.end(JSON.stringify(obj));
};

class Router {
  constructor() {
    this.routes = [];
  }

  handle(req, res) {
    return this.routes.find((r) => r.path === req.url);
  }
}

const retry = async (fn, times) => {
  for (let i = 0; i < times; i++) {
    try { return await fn(); } catch (e) { if (i === times - 1) throw e; }
  }
};

module.exports = { createServer, Router, retry };
