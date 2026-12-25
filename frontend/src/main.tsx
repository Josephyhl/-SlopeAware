import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import App from "./App";
import "./index.css";
import { createDemoServices } from "./services/demo";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App services={createDemoServices()} />
  </StrictMode>,
);
