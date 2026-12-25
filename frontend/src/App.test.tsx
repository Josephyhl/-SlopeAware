import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import App from "./App";
import { createDemoServices } from "./services/demo";

vi.mock("./map/RouteMap", () => ({ default: () => <div data-testid="map" /> }));

beforeAll(() => {
  globalThis.ResizeObserver ??= class {
    observe() {}
    unobserve() {}
    disconnect() {}
  } as unknown as typeof ResizeObserver;
});

const setup = () => {
  const user = userEvent.setup();
  render(<App services={createDemoServices(0)} />);
  return user;
};

describe("App", () => {
  it("shows the real route and an empty analysis state", async () => {
    setup();
    expect(await screen.findByText("12.3 km")).toBeInTheDocument();
    expect(screen.getByText("Real route")).toBeInTheDocument();
    expect(screen.getByText("No analysis yet")).toBeInTheDocument();
  });

  it("labels the analysis as simulated, never as a prediction", async () => {
    const user = setup();
    await screen.findByText("12.3 km");
    await user.click(screen.getByRole("button", { name: /analyze route/i }));
    expect(await screen.findByText("Simulated exceedance")).toBeInTheDocument();
    expect(screen.getAllByText("Demo heuristic").length).toBeGreaterThan(0);
    expect(screen.getByText(/Not a crash probability/)).toBeInTheDocument();
    expect(screen.queryByText(/probability of (an )?accident/i)).not.toBeInTheDocument();
  });

  it("blocks unknown locations instead of pretending to search", async () => {
    const user = setup();
    await screen.findByText("12.3 km");
    const [origin] = screen.getAllByRole("combobox");
    await user.clear(origin);
    await user.type(origin, "Boston Common");
    expect(screen.getByRole("alert")).toHaveTextContent(/cannot search other addresses/);
    expect(screen.getByRole("button", { name: /analyze route/i })).toBeDisabled();
    expect(screen.getByText(/No demo location matches/)).toBeInTheDocument();
  });

  it("swaps origin and destination", async () => {
    const user = setup();
    await screen.findByText("12.3 km");
    await user.click(screen.getByRole("button", { name: /swap origin and destination/i }));
    await waitFor(() => expect(screen.getAllByRole("combobox")[0]).toHaveValue("Mansfield Base Area parking"));
    expect(await screen.findByText(/Shown in reverse/)).toBeInTheDocument();
  });

  it("compares vehicle setups on the analyzed route", async () => {
    const user = setup();
    await screen.findByText("12.3 km");
    await user.click(screen.getByRole("button", { name: /analyze route/i }));
    await screen.findByText("Simulated exceedance");
    await user.click(screen.getByRole("button", { name: /compare/i }));
    const cell = await screen.findByRole("button", { name: /4WD with Studded winter tires/ });
    await user.click(cell);
    expect(cell).toHaveAttribute("aria-pressed", "true");
  });
});
