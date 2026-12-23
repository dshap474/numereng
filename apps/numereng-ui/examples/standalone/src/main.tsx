/**
 * Browser entry for the numereng-ui standalone example.
 *
 * USAGE: loaded by index.html.
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import { NumerengRouterProvider } from 'numereng-ui';
import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';

import 'numereng-ui/charts/styles.css';
import './app.css';

import { App } from './App';
import { historyAdapter } from './router';

// --------------------------------------------------------------------------- #
// Bootstrap
// --------------------------------------------------------------------------- #

const rootEl = document.getElementById('root');
if (!rootEl) throw new Error('Root element #root not found');

createRoot(rootEl).render(
  <StrictMode>
    <NumerengRouterProvider adapter={historyAdapter}>
      <App />
    </NumerengRouterProvider>
  </StrictMode>,
);
